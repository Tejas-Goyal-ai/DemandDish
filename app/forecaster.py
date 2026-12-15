import json
import re
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd

from app.database import DATASET_TAG, METRICS_PATH, MODELS_DIR, get_connection
from ml.features import FEATURE_COLS, build_features

_SAFE_DISH_RE = re.compile(r"^[A-Z0-9_-]+$")


def sanitize_dish_name(dish_name: str) -> str:
    cleaned = re.sub(r"\s+", "_", dish_name.strip().upper())
    if not cleaned or not _SAFE_DISH_RE.match(cleaned):
        raise ValueError(
            f"Invalid dish name '{dish_name}'. Use only letters, numbers, spaces, '-' or '_'."
        )
    return cleaned


def has_trained_models(dataset_tag: str = DATASET_TAG) -> bool:
    if not MODELS_DIR.exists() or not any(MODELS_DIR.glob("*.joblib")):
        return False
    conn = get_connection()
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM dishes WHERE dataset_tag = ?",
            (dataset_tag,),
        ).fetchone()[0]
        return count > 0
    finally:
        conn.close()


def get_tomorrow_forecast(dataset_tag: str = DATASET_TAG) -> dict:
    """
    Predicts servings for 'tomorrow' (last_date_in_data + 1 day) for every dish
    using the exact same build_features() function used during training.
    """
    conn = get_connection()
    try:
        dishes = conn.execute(
            "SELECT dish_id, name FROM dishes WHERE dataset_tag = ? ORDER BY dish_id",
            (dataset_tag,),
        ).fetchall()

        forecasts = []
        last_date_str = None
        tomorrow_str = None

        for dish in dishes:
            dish_id = dish["dish_id"]
            dish_name = dish["name"]

            try:
                safe_name = sanitize_dish_name(dish_name)
            except ValueError:
                continue

            model_path = (MODELS_DIR / f"{safe_name}.joblib").resolve()
            if model_path.parent != MODELS_DIR.resolve() or not model_path.exists():
                continue

            df = pd.read_sql_query(
                """
                SELECT date, servings, is_holiday
                FROM daily_sales
                WHERE dish_id = ? AND dataset_tag = ?
                ORDER BY date
                """,
                conn,
                params=(dish_id, dataset_tag),
            )
            if df.empty:
                continue

            df["date"] = pd.to_datetime(df["date"])
            last_date = df["date"].max()
            tomorrow = last_date + timedelta(days=1)

            last_date_str = last_date.strftime("%Y-%m-%d")
            tomorrow_str = tomorrow.strftime("%Y-%m-%d")

            tomorrow_row = pd.DataFrame(
                [{"date": tomorrow, "servings": np.nan, "is_holiday": 0}]
            )
            combined = pd.concat([df, tomorrow_row], ignore_index=True)
            feat_df = build_features(combined)

            X_tomorrow = feat_df.iloc[[-1]][FEATURE_COLS]
            lag_7_val = X_tomorrow["lag_7"].iloc[0]

            model = joblib.load(model_path)
            raw_pred = float(np.clip(model.predict(X_tomorrow)[0], 0, None))

            forecasts.append(
                {
                    "dish_id": dish_id,
                    "dish": dish_name,
                    "predicted_servings": int(round(raw_pred)),
                    "raw_prediction": round(raw_pred, 1),
                    "same_day_last_week": None if pd.isna(lag_7_val) else int(round(float(lag_7_val))),
                }
            )

        return {
            "last_data_date": last_date_str,
            "forecast_date": tomorrow_str,
            "forecasts": forecasts,
        }
    finally:
        conn.close()


def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_evaluation_series(
    dish_name: str,
    limit: int = 60,
    dataset_tag: str = DATASET_TAG,
) -> list[dict]:
    """Returns the last N test-set days of Actual vs Model vs Baseline for Chart.js."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT e.date, e.actual_servings, e.model_pred, e.baseline_pred
            FROM model_evaluations e
            JOIN dishes d ON e.dish_id = d.dish_id
            WHERE UPPER(d.name) = UPPER(?) AND d.dataset_tag = ? AND e.dataset_tag = ?
            ORDER BY e.date DESC
            LIMIT ?
            """,
            (dish_name, dataset_tag, dataset_tag, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]
    finally:
        conn.close()
