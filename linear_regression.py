import sqlite3
import numpy as np
import pandas as pd

SOURCE_DB = "model_data.db"
OUTPUT_DB = "regression_data.db"

PREDICTION_HORIZON = 3
TRAIN_SPLIT = 0.80

FEATURES = [
    "ma5_ratio",
    "ma10_ratio",
    "ma20_ratio",
    "ma50_ratio",
    "return_1",
    "return_2",
    "return_3",
    "return_5",
    "return_6",
    "return_10",
    "volatility_5",
    "volatility_10",
    "volatility_20",
    "volume_change",
    "volume_ratio",
    "momentum_acceleration",
]


def load_data():
    conn = sqlite3.connect(SOURCE_DB)

    df = pd.read_sql_query(
        """
        SELECT *
        FROM stock_data
        ORDER BY symbol, ts_utc
        """,
        conn,
    )

    conn.close()
    return df


def create_features(df):
    df = df.copy()

    required_columns = [
        "symbol",
        "ts_utc",
        "close",
        "volume",
    ]

    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["ts_utc"] = pd.to_datetime(
        df["ts_utc"],
        errors="coerce",
        utc=True,
    )

    df["close"] = pd.to_numeric(
        df["close"],
        errors="coerce",
    )

    df["volume"] = pd.to_numeric(
        df["volume"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "symbol",
            "ts_utc",
            "close",
            "volume",
        ]
    )

    df = df.drop_duplicates(
        subset=["symbol", "ts_utc"],
        keep="last",
    )

    df = df.sort_values(["symbol", "ts_utc"]).reset_index(drop=True)

    groups = df.groupby(
        "symbol",
        sort=False,
    )

    # Moving average ratios
    for period in [5, 10, 20, 50]:
        moving_average = groups["close"].transform(
            lambda series: series.rolling(
                window=period,
                min_periods=period,
            ).mean()
        )

        df[f"ma{period}_ratio"] = (df["close"] / moving_average) - 1

    # Historical returns
    for period in [1, 2, 3, 5, 6, 10]:
        previous_close = groups["close"].shift(period)

        df[f"return_{period}"] = (df["close"] / previous_close) - 1

    # Volatility
    for period in [5, 10, 20]:
        df[f"volatility_{period}"] = df.groupby("symbol")["return_1"].transform(
            lambda series: series.rolling(
                window=period,
                min_periods=period,
            ).std()
        )

    # Volume features
    previous_volume = groups["volume"].shift(1)

    df["volume_change"] = (df["volume"] / previous_volume) - 1

    average_volume = df.groupby("symbol")["volume"].transform(
        lambda series: series.rolling(
            window=20,
            min_periods=20,
        ).mean()
    )

    df["volume_ratio"] = (df["volume"] / average_volume) - 1

    # Momentum acceleration
    df["momentum_acceleration"] = df["return_3"] - df["return_6"]

    # Target: return over the next three consecutive
    # five-minute observations (15 minutes).

    future_close = groups["close"].shift(-PREDICTION_HORIZON)

    future_timestamp = groups["ts_utc"].shift(-PREDICTION_HORIZON)

    df["target_elapsed_minutes"] = (
        future_timestamp - df["ts_utc"]
    ).dt.total_seconds() / 60

    # Compare exchange-local dates to prevent overnight
    # and weekend targets.
    df["session_date"] = df["ts_utc"].dt.tz_convert("America/New_York").dt.date

    df["future_session_date"] = future_timestamp.dt.tz_convert(
        "America/New_York"
    ).dt.date

    df["future_return"] = (future_close / df["close"]) - 1

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return df


def save_datasets(training_df, testing_df, prediction_df):
    conn = sqlite3.connect(OUTPUT_DB)

    training_df.to_sql(
        "training_examples",
        conn,
        if_exists="replace",
        index=False,
    )

    testing_df.to_sql(
        "testing_examples",
        conn,
        if_exists="replace",
        index=False,
    )

    prediction_df.to_sql(
        "prediction_examples",
        conn,
        if_exists="replace",
        index=False,
    )

    conn.close()


def main():
    print("Loading stock data...")

    df = load_data()

    if df.empty:
        raise ValueError("No stock data was found in the source database.")

    print(f"Loaded {len(df)} rows.")

    print("Creating features...")

    df = create_features(df)

    # Prediction data does not require a known future return.
    prediction_df = df.dropna(subset=FEATURES).copy()

    # Training and testing require a known target.
    training_df = df.dropna(
        subset=FEATURES
        + [
            "future_return",
            "target_elapsed_minutes",
            "future_session_date",
        ]
    ).copy()

    # Only keep targets exactly 15 minutes ahead
    # and within the same regular trading date.
    training_df = training_df[
        (training_df["target_elapsed_minutes"] == 15)
        & (training_df["session_date"] == training_df["future_session_date"])
    ].copy()

    if training_df.empty:
        raise ValueError("No usable training rows were created.")

    # Split chronologically using unique timestamps.
    timestamps = np.sort(training_df["ts_utc"].unique())

    split_index = int(len(timestamps) * TRAIN_SPLIT)

    split_index = max(1, min(split_index, len(timestamps) - 1))

    split_timestamp = timestamps[split_index]

    train_df = training_df[training_df["ts_utc"] < split_timestamp].copy()
    test_df = training_df[training_df["ts_utc"] >= split_timestamp].copy()

    train_df = (
        train_df.sort_values(["symbol", "ts_utc"])
        .groupby(
            "symbol",
            group_keys=False,
        )
        .apply(
            lambda group: (
                group.iloc[:-PREDICTION_HORIZON]
                if len(group) > PREDICTION_HORIZON
                else group.iloc[0:0]
            )
        )
        .reset_index(drop=True)
    )

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Training or testing dataset is empty. " "Collect more stock data."
        )

    print(f"Training rows: {len(train_df)}")
    print(f"Testing rows: {len(test_df)}")
    print(f"Prediction rows: {len(prediction_df)}")

    print("Saving datasets...")

    save_datasets(
        train_df,
        test_df,
        prediction_df,
    )

    print("Dataset creation completed.")


if __name__ == "__main__":
    main()
