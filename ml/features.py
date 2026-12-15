import numpy as np
import pandas as pd

FEATURE_COLS = [
    "day_of_week",
    "is_weekend",
    "month",
    "day_of_month",
    "is_holiday",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
    "same_dow_mean_4w",
]


def build_features(dish_df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a DataFrame for a single dish with columns ['date', 'servings', 'is_holiday'].
    Reindexes to a full daily calendar so closed days stay NaN and lags align to exact
    calendar days (e.g., lag_7 is always 7 calendar days ago, never shifted by closures).
    All lag/rolling features use strictly past data (shift >= 1) to prevent leakage.
    """
    df = dish_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"]).set_index("date")

    # Reindex to continuous daily calendar (closed days become NaN, NOT 0)
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(full_idx)
    df.index.name = "date"

    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)

    # Calendar features (known in advance for tomorrow)
    df["day_of_week"] = df.index.day_of_week  # 0=Mon ... 6=Sun
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df.index.month
    df["day_of_month"] = df.index.day

    # Past-only lag features
    df["lag_1"] = df["servings"].shift(1)
    df["lag_7"] = df["servings"].shift(7)
    df["lag_14"] = df["servings"].shift(14)
    df["lag_21"] = df["servings"].shift(21)
    df["lag_28"] = df["servings"].shift(28)

    # Past-only rolling statistics (shift(1) ensures today's sales are never included)
    past_sales = df["servings"].shift(1)
    df["rolling_mean_7"] = past_sales.rolling(window=7, min_periods=3).mean()
    df["rolling_std_7"] = past_sales.rolling(window=7, min_periods=3).std()
    df["rolling_mean_28"] = past_sales.rolling(window=28, min_periods=7).mean()

    # Average of the same weekday over the last 4 weeks (ignoring closed-day NaNs)
    df["same_dow_mean_4w"] = df[["lag_7", "lag_14", "lag_21", "lag_28"]].mean(axis=1)

    return df.reset_index()