import json
import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from features import FEATURE_COLS, build_features

DB_PATH = os.path.join("artifacts", "demanddish.db")
MODELS_DIR = os.path.join("artifacts", "models")
METRICS_PATH = os.path.join("artifacts", "metrics.json")
DATASET_TAG = "mendeley_stuttgart"


def train_and_evaluate() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    try:
        dishes = conn.execute(
            "SELECT dish_id, name FROM dishes WHERE dataset_tag = ? ORDER BY dish_id",
            (DATASET_TAG,),
        ).fetchall()

        # Clear old evaluation rows before inserting fresh ones
        conn.execute("DELETE FROM model_evaluations")

        metrics_summary = {}
        eval_rows_to_insert = []

        print(
            f"{'DISH':<12} | {'MODEL MAE':>9} | {'BASE MAE':>8} | "
            f"{'MODEL RMSE':>10} | {'BASE RMSE':>9} | {'BEATS BASE?'}"
        )
        print("-" * 76)

        for dish_id, dish_name in dishes:
            query = """
                SELECT date, servings, is_holiday
                FROM daily_sales
                WHERE dish_id = ? AND dataset_tag = ?
                ORDER BY date
            """
            raw_df = pd.read_sql_query(query, conn, params=(dish_id, DATASET_TAG))

            # Build features on continuous calendar, then keep only open days
            feat_df = build_features(raw_df)
            open_df = feat_df.dropna(subset=["servings"]).reset_index(drop=True)

            # Chronological 80/20 split (strictly by date, never random)
            split_idx = int(len(open_df) * 0.80)
            train_df = open_df.iloc[:split_idx].copy()
            test_df = open_df.iloc[split_idx:].copy()

            # Drop the very first 28 warm-up days from train where lags are mostly empty
            train_df = train_df.iloc[28:].copy()

            X_train, y_train = train_df[FEATURE_COLS], train_df["servings"]
            X_test, y_test = test_df[FEATURE_COLS], test_df["servings"]

            # HistGradientBoostingRegressor handles NaN lags natively (e.g., closed holidays)
            model = HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=42,
            )
            model.fit(X_train, y_train)

            # Predict on test set (clip at 0 since servings cannot be negative)
            model_preds = np.clip(model.predict(X_test), 0, None)
            baseline_preds = test_df["lag_7"].values

            # Evaluate only on test days where baseline (lag_7) exists for a fair apples-to-apples comparison
            valid_mask = ~np.isnan(baseline_preds)
            y_eval = y_test.values[valid_mask]
            m_eval = model_preds[valid_mask]
            b_eval = baseline_preds[valid_mask]

            model_mae = float(mean_absolute_error(y_eval, m_eval))
            base_mae = float(mean_absolute_error(y_eval, b_eval))
            model_rmse = float(root_mean_squared_error(y_eval, m_eval))
            base_rmse = float(root_mean_squared_error(y_eval, b_eval))
            beats_baseline = model_mae < base_mae

            print(
                f"{dish_name:<12} | {model_mae:9.2f} | {base_mae:8.2f} | "
                f"{model_rmse:10.2f} | {base_rmse:9.2f} | {'YES' if beats_baseline else 'NO'}"
            )

            metrics_summary[dish_name] = {
                "model_mae": round(model_mae, 2),
                "baseline_mae": round(base_mae, 2),
                "model_rmse": round(model_rmse, 2),
                "baseline_rmse": round(base_rmse, 2),
                "beats_baseline": beats_baseline,
                "test_days": int(valid_mask.sum()),
            }

            # Store out-of-sample predictions in SQLite for dashboard & LangGraph agent
            for dt, act, m_pred, b_pred in zip(
                test_df["date"].dt.strftime("%Y-%m-%d"),
                y_test.values,
                model_preds,
                baseline_preds,
            ):
                eval_rows_to_insert.append(
                    (
                        dt,
                        dish_id,
                        float(act),
                        round(float(m_pred), 2),
                        None if np.isnan(b_pred) else round(float(b_pred), 2),
                    )
                )

            # Refit on ALL open days (after 28-day warm-up) before saving for tomorrow's forecast
            full_train = open_df.iloc[28:].copy()
            final_model = HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=42,
            )
            final_model.fit(full_train[FEATURE_COLS], full_train["servings"])
            joblib.dump(final_model, os.path.join(MODELS_DIR, f"{dish_name}.joblib"))

        conn.executemany(
            """
            INSERT INTO model_evaluations (date, dish_id, actual_servings, model_pred, baseline_pred)
            VALUES (?, ?, ?, ?, ?)
            """,
            eval_rows_to_insert,
        )
        conn.commit()

        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics_summary, f, indent=2)

        print(f"\nSaved {len(dishes)} models to {MODELS_DIR} and metrics to {METRICS_PATH}.")
        print(f"Saved {len(eval_rows_to_insert)} evaluation rows to SQLite.")
    finally:
        conn.close()


if __name__ == "__main__":
    train_and_evaluate()