"""Download five years of daily Alpaca bars into model_data.db.

The database is rebuilt on every run so GitHub Actions does not need a
persistent SQLite file. Alpaca's IEX feed is used for broad account access.
"""

import os
import sqlite3
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data import StockHistoricalDataClient
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

SYMBOLS = ["SPY", "QQQ", "AAPL", "AMZN", "NVDA", "GOOGL", "DIS", "MSFT", "WMT"]
DATABASE = "model_data.db"
YEARS_OF_HISTORY = 5


def get_completed_session_cutoff():
    """Do not use today's partial daily bar before the regular close settles."""
    now_ny = datetime.now(ZoneInfo("America/New_York"))
    today = now_ny.date()
    if now_ny.hour < 16 or (now_ny.hour == 16 and now_ny.minute < 15):
        return today - timedelta(days=1)
    return today


def main():
    api_key = os.getenv("API_KEY")
    secret_key = os.getenv("SECRET_KEY")
    if not api_key or not secret_key:
        raise RuntimeError("Set API_KEY and SECRET_KEY in the environment.")

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365 * YEARS_OF_HISTORY + 10)
    print(f"Downloading {YEARS_OF_HISTORY} years of daily bars for {', '.join(SYMBOLS)}")
    print("Feed: IEX | Adjustment: ALL")

    client = StockHistoricalDataClient(api_key, secret_key)
    request = StockBarsRequest(
        symbol_or_symbols=SYMBOLS,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        adjustment=Adjustment.ALL,
        feed=DataFeed.IEX,
        limit=10000,
    )
    bars = client.get_stock_bars(request)
    frame = bars.df.reset_index() if not bars.df.empty else pd.DataFrame()

    if frame.empty:
        raise RuntimeError("Alpaca returned no daily bars. Check credentials and market-data access.")

    frame = frame.rename(columns={"timestamp": "ts_utc"})
    required = ["symbol", "ts_utc", "open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise RuntimeError(f"Alpaca response is missing columns: {missing}")

    frame["ts_utc"] = pd.to_datetime(frame["ts_utc"], utc=True)
    frame["session_date"] = frame["ts_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
    cutoff = get_completed_session_cutoff().isoformat()
    frame = frame[frame["session_date"] <= cutoff].copy()
    frame = frame.drop_duplicates(["symbol", "ts_utc"], keep="last")
    frame = frame.sort_values(["symbol", "ts_utc"])

    found = set(frame["symbol"].unique())
    missing_symbols = sorted(set(SYMBOLS) - found)
    if missing_symbols:
        raise RuntimeError(f"No historical bars returned for: {', '.join(missing_symbols)}")

    frame["ts_utc"] = frame["ts_utc"].astype(str)
    with sqlite3.connect(DATABASE) as conn:
        frame.to_sql("stock_data", conn, if_exists="replace", index=False)

    print(f"Saved {len(frame):,} rows to {DATABASE}")
    print("Latest rows by symbol:")
    print(frame.groupby("symbol").agg(latest=("session_date", "max"), rows=("close", "size")).to_string())


if __name__ == "__main__":
    main()
