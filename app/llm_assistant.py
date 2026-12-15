import os
from typing import Any
from google import genai
from google.genai import types

from app.database import DATASET_TAG, get_connection
from app.forecaster import get_metrics, get_tomorrow_forecast, has_trained_models
from app.inventory import calculate_shopping_list

MODEL_ID = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = """You are DemandDish Kitchen Assistant, a concise, practical AI helper for a restaurant manager.
Rules:
- ALWAYS call the provided tools to fetch real numbers before answering. Never invent servings, stock levels, or sales dates.
- Keep answers crisp, structured, and kitchen-ready (short bullets or ready-to-send supplier messages).
- If a dish has no recipe mapped in the database, state that clearly instead of guessing ingredient amounts.
- When asked to draft a WhatsApp/supplier order message, include only items where to_buy > 0 unless the user asks for everything.
"""


def get_tomorrow_prep_and_shopping() -> dict[str, Any]:
    """Returns tomorrow's forecasted dish servings and the full ingredient shopping list."""
    if not has_trained_models():
        return {"error": "No trained models yet. Upload a sales CSV first."}
    forecast_data = get_tomorrow_forecast()
    shopping_list = calculate_shopping_list(forecast_data["forecasts"])
    return {
        "last_data_date": forecast_data["last_data_date"],
        "forecast_date": forecast_data["forecast_date"],
        "forecasts": forecast_data["forecasts"],
        "shopping_list": shopping_list,
    }


def simulate_extra_servings(dish_name: str, extra_servings: int) -> dict[str, Any]:
    """
    Calculates extra raw ingredients required if a restaurant receives an extra booking
    for a specific dish (e.g., +25 servings of Chicken), and shows updated to_buy amounts.
    """
    if extra_servings <= 0:
        return {"error": "extra_servings must be a positive integer."}
    if not has_trained_models():
        return {"error": "No trained models yet."}

    forecast_data = get_tomorrow_forecast()
    base_shopping = {
        item["ingredient_id"]: item
        for item in calculate_shopping_list(forecast_data["forecasts"])
    }

    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT r.qty_per_dish, i.ingredient_id, i.name, i.unit, i.current_stock, i.reorder_buffer
            FROM recipes r
            JOIN ingredients i ON r.ingredient_id = i.ingredient_id
            WHERE LOWER(TRIM(r.dish_name)) = LOWER(TRIM(?))
            """,
            (dish_name,),
        ).fetchall()

        if not rows:
            return {
                "dish_name": dish_name,
                "extra_servings": extra_servings,
                "ingredients_impact": [],
                "note": f"No recipe found for '{dish_name}' in the recipes table.",
            }

        impact = []
        for row in rows:
            ing_id = row["ingredient_id"]
            extra_qty = round(float(row["qty_per_dish"]) * extra_servings, 2)
            base_item = base_shopping.get(ing_id, {})
            base_needed = float(base_item.get("needed_tomorrow", 0.0))
            new_needed = round(base_needed + extra_qty, 2)
            stock = float(row["current_stock"])
            buf = float(row["reorder_buffer"])
            new_to_buy = round(max(0.0, new_needed + buf - stock), 2)

            impact.append(
                {
                    "ingredient": row["name"],
                    "unit": row["unit"],
                    "extra_needed": extra_qty,
                    "new_total_needed": new_needed,
                    "current_stock": stock,
                    "new_to_buy": new_to_buy,
                }
            )

        return {
            "dish_name": dish_name,
            "extra_servings": extra_servings,
            "ingredients_impact": impact,
        }
    finally:
        conn.close()


def get_dish_sales_history(dish_name: str, days: int = 30) -> dict[str, Any]:
    """
    Returns recent historical sales stats (average, min, max, and top 5 peak days)
    for a dish over the last N days of uploaded sales data.
    """
    days = max(7, min(int(days), 365))
    conn = get_connection()
    try:
        dish_row = conn.execute(
            """
            SELECT dish_id, name FROM dishes
            WHERE dataset_tag = ? AND LOWER(TRIM(name)) = LOWER(TRIM(?))
            """,
            (DATASET_TAG, dish_name),
        ).fetchone()

        if not dish_row:
            all_dishes = [
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM dishes WHERE dataset_tag = ? ORDER BY name",
                    (DATASET_TAG,),
                ).fetchall()
            ]
            return {"error": f"Dish '{dish_name}' not found.", "available_dishes": all_dishes}

        rows = conn.execute(
            """
            SELECT date, servings, is_holiday
            FROM daily_sales
            WHERE dish_id = ? AND dataset_tag = ?
            ORDER BY date DESC
            LIMIT ?
            """,
            (dish_row["dish_id"], DATASET_TAG, days),
        ).fetchall()

        if not rows:
            return {"error": f"No sales records found for '{dish_row['name']}'."}

        servings_list = [float(r["servings"]) for r in rows]
        top_days = sorted(rows, key=lambda r: float(r["servings"]), reverse=True)[:5]

        return {
            "dish": dish_row["name"],
            "days_analyzed": len(rows),
            "date_range": f"{rows[-1]['date']} to {rows[0]['date']}",
            "avg_servings": round(sum(servings_list) / len(servings_list), 1),
            "min_servings": min(servings_list),
            "max_servings": max(servings_list),
            "top_5_days": [
                {"date": r["date"], "servings": float(r["servings"]), "is_holiday": bool(r["is_holiday"])}
                for r in top_days
            ],
        }
    finally:
        conn.close()


def get_model_accuracy_summary() -> dict[str, Any]:
    """Returns per-dish MAE, RMSE, and whether the model beats the last-week baseline."""
    metrics = get_metrics()
    if not metrics:
        return {"error": "No model metrics available yet."}
    return {"metrics": metrics}


def ask_kitchen_assistant(question: str) -> dict[str, Any]:
    """Runs a tool-enabled Gemini 3.5 Flash-Lite query grounded in DemandDish data."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "error",
            "reply": "GEMINI_API_KEY is not configured in .env yet. Add your Google AI Studio key and restart the server.",
        }

    if not has_trained_models():
        return {
            "status": "error",
            "reply": "Upload a sales CSV first so I have forecasts and inventory data to work with.",
        }

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=question.strip(),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[
                get_tomorrow_prep_and_shopping,
                simulate_extra_servings,
                get_dish_sales_history,
                get_model_accuracy_summary,
            ],
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MEDIUM,
            ),
        ),
    )

    return {
        "status": "ok",
        "model": MODEL_ID,
        "reply": (response.text or "I couldn't generate a response. Please try rephrasing.").strip(),
    }