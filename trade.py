"""Generate daily signals and submit Alpaca paper orders only."""

import os
import sqlite3
import hashlib
import joblib
import pandas as pd

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

DATABASE = "regression_data.db"
MODEL_FILE = "linear_regression_model.joblib"
PAPER_TRADING = True  # Deliberately hard-coded: this project cannot submit live orders.

BUY_THRESHOLD = 0.00020
SELL_THRESHOLD = -0.00020
MAX_POSITION_PERCENT = 0.05
MAX_POSITIONS = 5
MAX_TOTAL_EXPOSURE_PERCENT = MAX_POSITION_PERCENT * MAX_POSITIONS


def get_client():
    key, secret = os.getenv("API_KEY"), os.getenv("SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Set API_KEY and SECRET_KEY environment variables.")
    return TradingClient(key, secret, paper=PAPER_TRADING)


def main():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Missing {MODEL_FILE}; run train_model.py first.")
    saved = joblib.load(MODEL_FILE)
    if saved.get("horizon") != "next_session_open_to_close":
        raise RuntimeError("Model horizon mismatch. Retrain using the daily pipeline.")
    model, scaler, features = saved["model"], saved["scaler"], saved["features"]

    with sqlite3.connect(DATABASE) as conn:
        df = pd.read_sql_query("SELECT * FROM prediction_examples", conn)
    if df.empty:
        raise RuntimeError("No prediction rows. Run linear_regression.py first.")
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=features + ["close", "ts_utc"])
    latest = df.sort_values("ts_utc").groupby("symbol", as_index=False).tail(1).copy()
    latest["prediction"] = model.predict(scaler.transform(latest[features].astype(float)))
    latest = latest.sort_values("prediction", ascending=False)

    client = get_client()
    account = client.get_account()
    equity = float(account.equity)
    buying_power = float(account.buying_power)
    positions = {p.symbol: p for p in client.get_all_positions()}
    open_orders = client.get_orders()
    pending_symbols = {
        o.symbol for o in open_orders
        if str(getattr(o.status, "value", o.status)).lower()
        in {"new", "accepted", "pending_new", "partially_filled", "held"}
    }

    print("\nPAPER ACCOUNT")
    print(f"Equity: ${equity:,.2f} | Buying power: ${buying_power:,.2f}")
    print(f"Positions: {len(positions)}/{MAX_POSITIONS} | Per-position cap: {MAX_POSITION_PERCENT:.0%}")
    print("\nDaily next-session open-to-close predictions:")
    print(latest[["symbol", "session_date", "close", "prediction"]].to_string(index=False, formatters={"close": "${:,.2f}".format, "prediction": "{:+.5%}".format}))

    # First process exits. Never short: sell only shares already held.
    for symbol, position in list(positions.items()):
        match = latest[latest.symbol == symbol]
        if match.empty or symbol in pending_symbols:
            continue
        prediction = float(match.iloc[0].prediction)
        if prediction <= SELL_THRESHOLD and float(position.qty) > 0:
            try:
                order = MarketOrderRequest(symbol=symbol, qty=abs(float(position.qty)),
                                           side=OrderSide.SELL, time_in_force=TimeInForce.DAY)
                client.submit_order(order_data=order)
                print(f"SELL queued: {symbol}, qty={position.qty}, prediction={prediction:+.5%}")
            except Exception as exc:
                print(f"SELL failed for {symbol}: {exc}")

    # Refresh account positions; a sell queued after the close may not yet fill,
    # so positions still held count against capacity for this run.
    positions = {p.symbol: p for p in client.get_all_positions()}
    available_slots = max(0, MAX_POSITIONS - len(positions))
    per_position_budget = equity * MAX_POSITION_PERCENT
    total_exposure_cap = equity * MAX_TOTAL_EXPOSURE_PERCENT
    current_exposure = sum(abs(float(p.market_value)) for p in positions.values())

    for _, row in latest.iterrows():
        if available_slots <= 0:
            break
        symbol = row.symbol
        prediction = float(row.prediction)
        if prediction <= BUY_THRESHOLD or symbol in positions or symbol in pending_symbols:
            continue
        price = float(row.close)
        if price <= 0:
            continue
        remaining_exposure = max(0.0, total_exposure_cap - current_exposure)
        notional = min(per_position_budget, buying_power, remaining_exposure)
        if notional < 1:
            continue
        try:
            order = MarketOrderRequest(symbol=symbol, notional=round(notional, 2),
                                       side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
            client.submit_order(order_data=order)
            print(f"BUY queued: {symbol}, notional=${notional:,.2f}, prediction={prediction:+.5%}")
            buying_power -= notional
            current_exposure += notional
            available_slots -= 1
        except Exception as exc:
            print(f"BUY failed for {symbol}: {exc}")

    print("\nPaper trading run completed. Orders submitted after the close are queued for the next eligible session by Alpaca.")


if __name__ == "__main__":
    main()
