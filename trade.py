import os
import sqlite3
import joblib
import pandas as pd

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

DATABASE = "regression_data.db"
MODEL_FILE = "linear_regression_model.joblib"

BUY_THRESHOLD = 0.0004
SELL_THRESHOLD = -0.0004

MAX_POSITION_PERCENT = 0.05
MAX_POSITIONS = 10

PAPER_TRADING = True


def load_model():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

    saved_data = joblib.load(MODEL_FILE)

    return (
        saved_data["model"],
        saved_data["scaler"],
        saved_data["features"],
    )


def load_prediction_data():
    conn = sqlite3.connect(DATABASE)

    df = pd.read_sql_query(
        """
        SELECT *
        FROM prediction_examples
        ORDER BY symbol, ts_utc
        """,
        conn,
    )

    conn.close()

    return df


def create_trading_client():
    api_key = os.getenv("APCA_API_KEY_ID")
    secret_key = os.getenv("APCA_API_SECRET_KEY")

    if not api_key or not secret_key:
        raise ValueError(
            "Missing Alpaca API credentials. "
            "Set APCA_API_KEY_ID and APCA_API_SECRET_KEY."
        )

    return TradingClient(
        api_key,
        secret_key,
        paper=PAPER_TRADING,
    )


def get_latest_predictions(
    df,
    model,
    scaler,
    features,
):
    if df.empty:
        raise ValueError("Prediction dataset is empty.")

    df = df.copy()

    df["ts_utc"] = pd.to_datetime(
        df["ts_utc"],
        errors="coerce",
        utc=True,
    )

    df = df.dropna(subset=features)

    latest_rows = df.sort_values("ts_utc").groupby("symbol").tail(1).copy()

    if latest_rows.empty:
        raise ValueError("No symbols have valid prediction features.")

    X = latest_rows[features].astype(float)

    X_scaled = scaler.transform(X)

    latest_rows["prediction"] = model.predict(X_scaled)

    return latest_rows.sort_values(
        "prediction",
        ascending=False,
    )


def submit_market_order(
    trading_client,
    symbol,
    quantity,
    side,
):
    if quantity <= 0:
        return None

    order = MarketOrderRequest(
        symbol=symbol,
        qty=quantity,
        side=side,
        time_in_force=TimeInForce.DAY,
    )

    return trading_client.submit_order(order_data=order)


def trade():
    print("Loading saved model...")

    model, scaler, features = load_model()

    print("Loading prediction data...")

    df = load_prediction_data()

    predictions = get_latest_predictions(
        df,
        model,
        scaler,
        features,
    )

    trading_client = create_trading_client()

    account = trading_client.get_account()

    equity = float(account.equity)
    buying_power = float(account.buying_power)

    maximum_position_value = equity * MAX_POSITION_PERCENT

    print("\nAccount Information")
    print("----------------------------")
    print(f"Equity: ${equity:,.2f}")
    print(f"Buying power: ${buying_power:,.2f}")
    print(f"Maximum position value: " f"${maximum_position_value:,.2f}")

    positions = trading_client.get_all_positions()

    existing_positions = {position.symbol: position for position in positions}

    print(f"\nExisting positions: " f"{len(existing_positions)}")

    # Sell positions when their prediction falls below
    # the configured sell threshold.
    for symbol, position in list(existing_positions.items()):
        matching = predictions[predictions["symbol"] == symbol]

        if matching.empty:
            continue

        prediction = float(matching.iloc[0]["prediction"])

        print(f"\n{symbol}: prediction={prediction:.6f}")

        if prediction < SELL_THRESHOLD:
            try:
                quantity = abs(float(position.qty))

                print(f"Selling {quantity} shares of {symbol}")

                submit_market_order(
                    trading_client,
                    symbol,
                    quantity,
                    OrderSide.SELL,
                )

            except Exception as error:
                print(f"Could not sell {symbol}: {error}")

    # Refresh positions after sell orders have been submitted.
    positions = trading_client.get_all_positions()

    existing_positions = {position.symbol: position for position in positions}

    # Determine how many additional positions can be opened.
    available_slots = max(
        0,
        MAX_POSITIONS - len(existing_positions),
    )

    if available_slots == 0:
        print("\nMaximum number of positions reached.")
        return

    print(f"\nAvailable position slots: {available_slots}")

    # Buy symbols with predictions above the buy threshold.
    for _, row in predictions.iterrows():
        if available_slots <= 0:
            break

        symbol = row["symbol"]
        prediction = float(row["prediction"])
        price = float(row["close"])

        if prediction <= BUY_THRESHOLD:
            continue

        if symbol in existing_positions:
            continue

        if price <= 0:
            continue

        position_value = min(
            maximum_position_value,
            buying_power,
        )

        quantity = int(position_value // price)

        if quantity <= 0:
            continue

        estimated_cost = quantity * price

        print(f"\nBuy signal: {symbol}")
        print(f"Prediction: {prediction:.6f}")
        print(f"Price: ${price:.2f}")
        print(f"Quantity: {quantity}")
        print(f"Estimated cost: ${estimated_cost:,.2f}")

        try:
            submit_market_order(
                trading_client,
                symbol,
                quantity,
                OrderSide.BUY,
            )

            buying_power -= estimated_cost
            available_slots -= 1

        except Exception as error:
            print(f"Could not buy {symbol}: {error}")

    print("\nTrading process completed.")


if __name__ == "__main__":
    trade()
