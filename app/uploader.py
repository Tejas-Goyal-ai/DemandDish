import io
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from app.database import DATASET_TAG, METRICS_PATH, MODELS_DIR, get_connection, init_db
from app.forecaster import sanitize_dish_name
from ml.features import FEATURE_COLS, build_features

MIN_DAYS = 90
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


def parse_and_validate_csv(file_bytes: bytes) -> pd.DataFrame:
    """
    Accepts either:
      - Long format: date, dish, servings [, is_holiday]
      - Wide format: date, DishA, DishB, ... [, is_holiday]
    Returns a clean long DataFrame: [date, dish, servings, is_holiday].
    """
    if len(file_bytes) > MAX_FILE_BYTES:
        raise ValueError("File is too large (max 10 MB).")

    try:
        raw = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read CSV: {exc}")

    if raw.empty:
        raise ValueError("CSV file is empty.")

    raw.columns = [str(c).strip() for c in raw.columns]
    lower_map = {c.lower(): c for c in raw.columns}

    if "date" not in lower_map:
        raise ValueError("CSV must contain a 'date' column (YYYY-MM-DD).")

    date_col = lower_map["date"]
    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    if raw[date_col].isna().any():
        bad_count = int(raw[date_col].isna().sum())
        raise ValueError(f"Found {bad_count} invalid date rows. Use YYYY-MM-DD format.")

    holiday_col = lower_map.get("is_holiday")

    if "dish" in lower_map and "servings" in lower_map:
        dish_col = lower_map["dish"]
        serv_col = lower_map["servings"]
        df = pd.DataFrame(
            {
                "date": raw[date_col],
                "dish": raw[dish_col].astype(str).map(sanitize_dish_name),
                "servings": pd.to_numeric(raw[serv_col], errors="coerce"),
                "is_holiday": pd.to_numeric(raw[holiday_col], errors="coerce").fillna(0).astype(int)
                if holiday_col
                else 0,
            }
        )
    else:
        dish_cols = [c for c in raw.columns if c not in (date_col, holiday_col)]
        if not dish_cols:
            raise ValueError("No dish columns found. Include at least one dish sales column.")

        id_vars = [date_col] + ([holiday_col] if holiday_col else [])
        melted = raw.melt(id_vars=id_vars, value_vars=dish_cols, var_name="dish", value_name="servings")
        df = pd.DataFrame(
            {
                "date": melted[date_col],
                "dish": melted["dish"].astype(str).map(sanitize_dish_name),
                "servings": pd.to_numeric(melted["servings"], errors="coerce"),
                "is_holiday": pd.to_numeric(melted[holiday_col], errors="coerce").fillna(0).astype(int)
                if holiday_col
                else 0,
            }
        )

    df = df.dropna(subset=["servings"])
    if df.empty:
        raise ValueError("No valid numeric servings rows found in CSV.")
    if (df["servings"] < 0).any():
        raise ValueError("Servings cannot be negative.")

    df = (
        df.groupby(["date", "dish"], as_index=False)
        .agg({"servings": "sum", "is_holiday": "max"})
        .sort_values(["dish", "date"])
    )

    valid_dishes = []
    skipped_dishes = []
    for dish_name, grp in df.groupby("dish"):
        unique_days = grp["date"].nunique()
        if unique_days >= MIN_DAYS:
            valid_dishes.append(dish_name)
        else:
            skipped_dishes.append(f"{dish_name} ({unique_days} days)")

    if not valid_dishes:
        raise ValueError(
            f"Not enough history to train. Every dish needs at least {MIN_DAYS} days of sales "
            f"(found: {', '.join(skipped_dishes)})."
        )

    return df[df["dish"].isin(valid_dishes)].copy()


def ingest_and_retrain(file_bytes: bytes, dataset_tag: str = DATASET_TAG) -> dict:
    """Validates CSV, replaces active sales data in SQLite, and retrains all dish models."""
    init_db()
    df = parse_and_validate_csv(file_bytes)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    conn = get_connection()
    try:
        conn.execute("DELETE FROM model_evaluations WHERE dataset_tag = ?", (dataset_tag,))
        conn.execute("DELETE FROM daily_sales WHERE dataset_tag = ?", (dataset_tag,))
        conn.execute("DELETE FROM dishes WHERE dataset_tag = ?", (dataset_tag,))

        dish_names = sorted(df["dish"].unique().tolist())
        dish_id_map: dict[str, int] = {}
        for name in dish_names:
            cur = conn.execute(
                "INSERT INTO dishes (name, dataset_tag) VALUES (?, ?)",
                (name, dataset_tag),
            )
            dish_id_map[name] = cur.lastrowid

        sales_rows = [
            (
                row.date.strftime("%Y-%m-%d"),
                dish_id_map[row.dish],
                float(row.servings),
                int(row.is_holiday),
                dataset_tag,
            )
            for row in df.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT INTO daily_sales (date, dish_id, servings, is_holiday, dataset_tag)
            VALUES (?, ?, ?, ?, ?)
            """,
            sales_rows,
        )

        metrics: dict = {}
        eval_rows: list[tuple] = []
        trained_stems: set[str] = set()

        for dish_name in dish_names:
            safe_name = sanitize_dish_name(dish_name)
            trained_stems.add(safe_name)

            dish_df = df[df["dish"] == dish_name].sort_values("date").copy()
            feat_df = build_features(dish_df).dropna(subset=["servings"]).reset_index(drop=True)

            split_idx = int(len(feat_df) * 0.8)
            warmup = min(28, max(0, split_idx - 15))
            train_df = feat_df.iloc[warmup:split_idx]
            test_df = feat_df.iloc[split_idx:]

            X_train, y_train = train_df[FEATURE_COLS], train_df["servings"]
            X_test, y_test = test_df[FEATURE_COLS], test_df["servings"]

            model = HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=42,
            )
            model.fit(X_train, y_train)

            preds = np.clip(model.predict(X_test), 0, None)
            baseline_raw = test_df["lag_7"].to_numpy()
            valid_mask = ~np.isnan(baseline_raw)
            if valid_mask.any():
                y_eval = y_test.to_numpy()[valid_mask]
                m_eval = preds[valid_mask]
                b_eval = baseline_raw[valid_mask]
                test_days = int(valid_mask.sum())
            else:
                fallback = float(train_df["servings"].mean())
                y_eval = y_test.to_numpy()
                m_eval = preds
                b_eval = np.full_like(y_eval, fallback, dtype=float)
                test_days = len(y_eval)

            model_mae = round(float(mean_absolute_error(y_eval, m_eval)), 2)
            base_mae = round(float(mean_absolute_error(y_eval, b_eval)), 2)
            model_rmse = round(float(root_mean_squared_error(y_eval, m_eval)), 2)
            base_rmse = round(float(root_mean_squared_error(y_eval, b_eval)), 2)

            metrics[dish_name] = {
                "model_mae": model_mae,
                "baseline_mae": base_mae,
                "model_rmse": model_rmse,
                "baseline_rmse": base_rmse,
                "test_days": test_days,
                "beats_baseline": model_mae < base_mae,
            }

            full_train = feat_df.iloc[warmup:]
            final_model = HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=42,
            )
            final_model.fit(full_train[FEATURE_COLS], full_train["servings"])
            model_path = (MODELS_DIR / f"{safe_name}.joblib").resolve()
            if model_path.parent != MODELS_DIR.resolve():
                raise ValueError(f"Unsafe model path for dish '{dish_name}'.")
            joblib.dump(final_model, model_path)

            dish_id = dish_id_map[dish_name]
            for dt, actual, pred, base in zip(test_df["date"], y_test, preds, baseline_raw):
                eval_rows.append(
                    (
                        dt.strftime("%Y-%m-%d"),
                        dish_id,
                        float(actual),
                        round(float(pred), 2),
                        None if np.isnan(base) else round(float(base), 2),
                        dataset_tag,
                    )
                )

        for existing_file in MODELS_DIR.glob("*.joblib"):
            if existing_file.stem not in trained_stems:
                existing_file.unlink(missing_ok=True)

        conn.executemany(
            """
            INSERT INTO model_evaluations
            (date, dish_id, actual_servings, model_pred, baseline_pred, dataset_tag)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            eval_rows,
        )
        conn.commit()
    finally:
        conn.close()

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return {
        "dishes_trained": len(dish_names),
        "dishes": dish_names,
        "total_rows": len(df),
        "date_range": f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}",
    }
