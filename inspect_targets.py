import sqlite3
import pandas as pd
import numpy as np

DATABASE = "model_data.db"
HORIZON = 3

conn = sqlite3.connect(DATABASE)

df = pd.read_sql_query(
    """
    SELECT symbol, ts_utc, close
    FROM stock_data
    ORDER BY symbol, ts_utc
    """,
    conn,
)

conn.close()

df["ts_utc"] = pd.to_datetime(
    df["ts_utc"],
    utc=True,
)

df["close"] = pd.to_numeric(
    df["close"],
    errors="coerce",
)

df = df.sort_values(["symbol", "ts_utc"]).reset_index(drop=True)

groups = df.groupby("symbol", sort=False)

df["future_close"] = groups["close"].shift(-HORIZON)

df["future_timestamp"] = groups["ts_utc"].shift(-HORIZON)

df["future_return"] = (df["future_close"] / df["close"]) - 1

df["elapsed_minutes"] = (df["future_timestamp"] - df["ts_utc"]).dt.total_seconds() / 60

print("\nLargest Future Returns")
print("----------------------------")

print(
    df.reindex(df["future_return"].abs().nlargest(20).index)[
        [
            "symbol",
            "ts_utc",
            "close",
            "future_timestamp",
            "future_close",
            "future_return",
            "elapsed_minutes",
        ]
    ].to_string(index=False)
)

print("\nElapsed Time Distribution")
print("----------------------------")

print(df["elapsed_minutes"].describe(percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]))

print("\nElapsed Time By Symbol")
print("----------------------------")

print(df.groupby("symbol")["elapsed_minutes"].describe())

print("\nLargest Price Changes")
print("----------------------------")

print(df.groupby("symbol")["close"].pct_change().abs().nlargest(15))
