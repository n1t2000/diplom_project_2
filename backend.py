from __future__ import annotations

import os
from typing import Optional, Dict, Any, List


import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from pydantic import BaseModel

from services.ai_chat_service import handle_ai_chat
from services.forecast_service import get_forecast_chart

app = FastAPI(title="ProdBot AI")

class ChatRequest(BaseModel):
    message: str


APP_TITLE = "Demand Forecasting System + Chat"
DEFAULT_CSV_PATH = os.environ.get(
    "DATASET_PATH",
    os.path.join(os.path.dirname(__file__), "retail_store_inventory.csv"),
)

TARGET_COL = "Units Sold"
DATE_COL = "Date"

CAT_COLS = ["Category", "Region", "Weather Condition", "Seasonality", "Store ID"]

NUM_COLS = [
    "Inventory Level",
    "Units Ordered",
    "Price",
    "Discount",
    "Competitor Pricing",
    "Holiday/Promotion",
]

DROP_COLS = ["Demand Forecast"]

app = FastAPI(title=APP_TITLE)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ForecastResponse(BaseModel):
    product_id: str
    store_id: Optional[str] = None
    horizon_days: int
    last_date_in_history: str
    predictions: List[Dict[str, Any]]


class ChatRequest(BaseModel):
    message: str



_df_cache: Optional[pd.DataFrame] = None


def load_dataset(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required = {DATE_COL, "Product ID", TARGET_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL])
    df["Product ID"] = df["Product ID"].astype(str)
    if "Store ID" in df.columns:
        df["Store ID"] = df["Store ID"].astype(str)
    df = df.dropna(subset=[TARGET_COL])

    return df


def get_df() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        _df_cache = load_dataset(DEFAULT_CSV_PATH)
    return _df_cache


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day"] = df[DATE_COL].dt.day
    df["month"] = df[DATE_COL].dt.month
    df["day_of_week"] = df[DATE_COL].dt.dayofweek
    return df



def train_for_product(df: pd.DataFrame) -> Dict[str, Any]:
    df = add_date_features(df)

    for c in DROP_COLS:
        if c in df.columns:
            df = df.drop(columns=[c])

    num_cols_ext = NUM_COLS + ["day", "month", "day_of_week"]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", "passthrough", num_cols_ext),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    )

    pipe = Pipeline([("pre", pre), ("rf", model)])

    X = df[CAT_COLS + num_cols_ext]
    y = df[TARGET_COL]

    pipe.fit(X, y)

    df_sorted = df.sort_values(DATE_COL)
    last_row = df_sorted.iloc[-1].to_dict()
    last_date = df_sorted.iloc[-1][DATE_COL]

    return {
        "pipe": pipe,
        "last_row": last_row,
        "last_date": last_date,
        "num_cols_ext": num_cols_ext,
    }


def make_future_rows(last_row: Dict[str, Any], last_date, horizon: int) -> pd.DataFrame:
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)

    rows = []
    for d in future_dates:
        r = dict(last_row)
        r[DATE_COL] = d
        r["day"] = d.day
        r["month"] = d.month
        r["day_of_week"] = d.dayofweek
        r.pop(TARGET_COL, None)
        rows.append(r)

    return pd.DataFrame(rows)


@app.get("/")
def root():
    return {"status": "ok", "message": "Backend is running"}


@app.get("/forecast", response_model=ForecastResponse)
def forecast(
    product_id: str = Query(...),
    store_id: Optional[str] = Query(None),
    horizon_days: int = Query(7, ge=1, le=30),
):
    df = get_df()

    sub = df[df["Product ID"] == product_id]
    if store_id and "Store ID" in sub.columns:
        sub = sub[sub["Store ID"] == store_id]

    if len(sub) < 30:
        raise HTTPException(status_code=400, detail="Not enough data")

    trained = train_for_product(sub)
    pipe = trained["pipe"]
    last_row = trained["last_row"]
    last_date = trained["last_date"]
    num_cols_ext = trained["num_cols_ext"]

    future_df = make_future_rows(last_row, last_date, horizon_days)
    X_future = future_df[CAT_COLS + num_cols_ext]
    preds = pipe.predict(X_future)

    predictions = []
    for d, p in zip(future_df[DATE_COL].dt.date, preds):
        predictions.append(
            {"date": str(d), "predicted_units_sold": float(p)}
        )

    return ForecastResponse(
        product_id=product_id,
        store_id=store_id,
        horizon_days=horizon_days,
        last_date_in_history=str(last_date.date()),
        predictions=predictions,
    )



@app.post("/chat")
def chat(payload: dict):
    message = payload.get("message", "")
    return handle_ai_chat(message)


@app.get("/forecast/chart/{product_id}")
def forecast_chart(product_id: str, horizon: int = 7):
    return get_forecast_chart(product_id, horizon)