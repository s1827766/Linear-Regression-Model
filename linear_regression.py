"""Create daily features and next-trading-session regression targets."""

import sqlite3
import numpy as np
import pandas as pd

SOURCE_DB = "model_data.db"
OUTPUT_DB = "regression_data.db"
TRAIN_SPLIT = 0.80

FEATURES = [
    "ma5_ratio", "ma10_ratio", "ma20_ratio", "ma50_ratio",
    "return_1", "return_2", "return_3", "return_5", "return_6", "return_10",
    "volatility_5", "volatility_10", "volatility_20",
    "volume_change", "volume_ratio", "momentum_acceleration",
]


def load_data():
    with sqlite3.connect(SOURCE_DB) as conn:
        return pd.read_sql_query("SELECT * FROM stock_data ORDER BY symbol, ts_utc", conn)


def create_features(df):
    df = df.copy()
    required = ["symbol", "ts_utc", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in stock_data: {missing}")

    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce")
    for column in ["close", "volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=required).drop_duplicates(["symbol", "ts_utc"], keep="last")
    df = df.sort_values(["symbol", "ts_utc"]).reset_index(drop=True)

    groups = df.groupby("symbol", sort=False)
    for period in [5, 10, 20, 50]:
        average = groups["close"].transform(lambda s: s.rolling(period, min_periods=period).mean())
        df[f"ma{period}_ratio"] = df["close"] / average - 1
    for period in [1, 2, 3, 5, 6, 10]:
        prior = groups["close"].shift(period)
        df[f"return_{period}"] = df["close"] / prior - 1
    for period in [5, 10, 20]:
        df[f"volatility_{period}"] = df.groupby("symbol")["return_1"].transform(
            lambda s: s.rolling(period, min_periods=period).std()
        )
    previous_volume = groups["volume"].shift(1)
    df["volume_change"] = df["volume"] / previous_volume - 1
    average_volume = df.groupby("symbol")["volume"].transform(
        lambda s: s.rolling(20, min_periods=20).mean()
    )
    df["volume_ratio"] = df["volume"] / average_volume - 1
    df["momentum_acceleration"] = df["return_3"] - df["return_6"]

    # The target is the next available daily bar for that ticker (normally
    # the next exchange session), not a fixed number of calendar days.
    df["target_open"] = groups["open"].shift(-1)
    df["target_close"] = groups["close"].shift(-1)
    df["target_ts_utc"] = groups["ts_utc"].shift(-1)
    # Orders are queued after the close for the next session open. Train the
    # model on the return available after that entry: next session open to close.
    df["future_return"] = df["target_close"] / df["target_open"] - 1
    df["session_date"] = df["ts_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
    df["target_session_date"] = df["target_ts_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
    return df.replace([np.inf, -np.inf], np.nan)


def save_tables(train_df, test_df, prediction_df):
    with sqlite3.connect(OUTPUT_DB) as conn:
        train_df.to_sql("training_examples", conn, if_exists="replace", index=False)
        test_df.to_sql("testing_examples", conn, if_exists="replace", index=False)
        prediction_df.to_sql("prediction_examples", conn, if_exists="replace", index=False)


def main():
    print("Loading downloaded daily stock data...")
    raw = load_data()
    if raw.empty:
        raise RuntimeError("model_data.db contains no stock_data rows. Run collect_data.py first.")
    print(f"Loaded {len(raw):,} daily bars across {raw['symbol'].nunique()} symbols.")

    df = create_features(raw)
    prediction_df = df.dropna(subset=FEATURES).copy()
    labeled = df.dropna(subset=FEATURES + ["future_return", "target_open", "target_close", "target_ts_utc"]).copy()
    if len(labeled) < 200:
        raise RuntimeError(f"Only {len(labeled)} labeled rows; need more history to train reliably.")

    dates = np.sort(labeled["ts_utc"].unique())
    split_idx = max(1, min(int(len(dates) * TRAIN_SPLIT), len(dates) - 1))
    split_ts = dates[split_idx]

    # Purge training observations whose next-session label reaches the test period.
    train_df = labeled[labeled["target_ts_utc"] < split_ts].copy()
    test_df = labeled[labeled["ts_utc"] >= split_ts].copy()
    if train_df.empty or test_df.empty:
        raise RuntimeError("Training or testing split is empty; collect more history.")

    print(f"Training rows: {len(train_df):,}")
    print(f"Testing rows: {len(test_df):,}")
    print(f"Prediction rows: {len(prediction_df):,}")
    print(f"Target: next available trading-session open-to-close return; split date: {pd.Timestamp(split_ts).date()}")
    save_tables(train_df, test_df, prediction_df)
    print(f"Saved datasets to {OUTPUT_DB}.")


if __name__ == "__main__":
    main()
