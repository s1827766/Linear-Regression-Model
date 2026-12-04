"""Download five years of daily Alpaca bars into model_data.db.

Each ticker is requested separately so the API's per-response bar limit
cannot truncate the final symbols in a multi-symbol response.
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
    """Avoid using today's partial daily bar before the regular close settles."""
    now_ny = datetime.now(ZoneInfo("America/New_York"))
    today = now_ny.date()
    if now_ny.hour < 16 or (now_ny.hour == 16 and now_ny.minute < 15):
        return today - timedelta(days=1)
    return today


def download_symbol(client, symbol, start, end):
    """Download one ticker, keeping its response below Alpaca's bar limit."""
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        adjustment=Adjustment.ALL,
        feed=DataFeed.IEX,
        limit=10000,
    )
    response = client.get_stock_bars(request)
    if response.df.empty:
        return pd.DataFrame()

    frame = response.df.reset_index()
    if "symbol" not in frame.columns:
        frame["symbol"] = symbol
    return frame


def main():
    api_key = os.getenv("API_KEY")
    secret_key = os.getenv("SECRET_KEY")
    if not api_key or not secret_key:
        raise RuntimeError("Set API_KEY and SECRET_KEY in the environment.")

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365 * YEARS_OF_HISTORY + 10)
    cutoff = get_completed_session_cutoff().isoformat()

    print(f"Downloading {YEARS_OF_HISTORY} years of daily bars for {', '.join(SYMBOLS)}")
    print("Feed: IEX | Adjustment: ALL | Requesting each symbol separately")

    client = StockHistoricalDataClient(api_key, secret_key)
    downloaded = []
    failures = []

    for symbol in SYMBOLS:
        print(f"\nDownloading {symbol}...", flush=True)
        try:
            frame = download_symbol(client, symbol, start, end)
            if frame.empty:
                failures.append(f"{symbol}: Alpaca returned zero bars")
                print(f"  ERROR: no bars returned for {symbol}", flush=True)
                continue

            required = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
            missing_columns = [column for column in required if column not in frame.columns]
            if missing_columns:
                failures.append(f"{symbol}: response missing columns {missing_columns}")
                print(f"  ERROR: response missing columns {missing_columns}", flush=True)
                continue

            frame = frame.rename(columns={"timestamp": "ts_utc"})
            frame["ts_utc"] = pd.to_datetime(frame["ts_utc"], utc=True)
            frame["session_date"] = (
                frame["ts_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
            )
            frame = frame[frame["session_date"] <= cutoff].copy()
            frame = frame.drop_duplicates(["symbol", "ts_utc"], keep="last")
            frame = frame.sort_values("ts_utc")

            if frame.empty:
                failures.append(f"{symbol}: no completed-session bars remained after cutoff {cutoff}")
                print(f"  ERROR: no completed bars remained after cutoff {cutoff}", flush=True)
                continue

            print(
                f"  OK: {len(frame):,} bars; "
                f"{frame['session_date'].min()} through {frame['session_date'].max()}",
                flush=True,
            )
            downloaded.append(frame)

        except Exception as exc:
            failures.append(f"{symbol}: {type(exc).__name__}: {exc}")
            print(f"  ERROR downloading {symbol}: {type(exc).__name__}: {exc}", flush=True)

    if failures:
        details = "\n  - ".join(failures)
        raise RuntimeError(
            "Data collection incomplete; model_data.db was NOT replaced.\n  - " + details
        )

    if len(downloaded) != len(SYMBOLS):
        raise RuntimeError(
            f"Expected data for {len(SYMBOLS)} symbols, received {len(downloaded)}. "
            "model_data.db was NOT replaced."
        )

    frame = pd.concat(downloaded, ignore_index=True)
    frame["ts_utc"] = frame["ts_utc"].astype(str)
    frame = frame.sort_values(["symbol", "ts_utc"])

    # Only replace the database after every requested symbol downloaded successfully.
    with sqlite3.connect(DATABASE) as conn:
        frame.to_sql("stock_data", conn, if_exists="replace", index=False)

    print(f"\nSaved {len(frame):,} rows to {DATABASE}")
    print("Latest rows by symbol:")
    print(
        frame.groupby("symbol").agg(
            latest=("session_date", "max"), rows=("close", "size")
        ).to_string()
    )


if __name__ == "__main__":
    main()
