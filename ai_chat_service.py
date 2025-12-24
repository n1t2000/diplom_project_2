import re
from services.forecast_service import get_forecast_chart


def extract_product_id(text: str):
    match = re.search(r"(P\d{4})", text.upper())
    return match.group(1) if match else None


def extract_horizon(text: str):
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else 7


def handle_ai_chat(message: str):
    product_id = extract_product_id(message)
    horizon = extract_horizon(message)

    if not product_id:
        return {
            "reply": "❗ Please specify product ID (e.g. P0003)"
        }

    try:
        data = get_forecast_chart(product_id, horizon)
        return {
            "reply": f"📈 Forecast generated for {product_id} ({horizon} days)",
            "data": data
        }
    except Exception as e:
        return {
            "reply": "⚠️ Failed to generate forecast",
            "error": str(e)
        }
