"""Train and evaluate the required ordinary multiple LinearRegression model."""

import sqlite3
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATABASE = "regression_data.db"
MODEL_FILE = "linear_regression_model.joblib"
TARGET = "future_return"
FEATURES = [
    "ma5_ratio", "ma10_ratio", "ma20_ratio", "ma50_ratio",
    "return_1", "return_2", "return_3", "return_5", "return_6", "return_10",
    "volatility_5", "volatility_10", "volatility_20",
    "volume_change", "volume_ratio", "momentum_acceleration",
]


def load_data():
    with sqlite3.connect(DATABASE) as conn:
        train = pd.read_sql_query("SELECT * FROM training_examples", conn)
        test = pd.read_sql_query("SELECT * FROM testing_examples", conn)
    return train, test


def main():
    train, test = load_data()
    if train.empty or test.empty:
        raise RuntimeError("Training/testing data is empty. Run linear_regression.py first.")

    X_train = train[FEATURES].astype(float)
    y_train = train[TARGET].astype(float)
    X_test = test[FEATURES].astype(float)
    y_test = test[TARGET].astype(float)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training ordinary multiple linear regression...")
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    direction = np.mean(np.sign(y_test) == np.sign(predictions))
    baseline_mae = mean_absolute_error(y_test, np.zeros(len(y_test)))
    correlation = np.corrcoef(y_test, predictions)[0, 1] if len(y_test) > 1 else float("nan")

    print("\nOut-of-sample evaluation (next-session open-to-close return)")
    print("---------------------------------------------")
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R²: {r2:.6f}")
    print(f"Directional accuracy: {direction:.2%}")
    print(f"Prediction correlation: {correlation:.6f}")
    print(f"Zero-return baseline MAE: {baseline_mae:.6f}")
    if mae >= baseline_mae:
        print("WARNING: Model did not beat the zero-return MAE baseline on this test set.")

    diagnostics = test[["symbol", "session_date"]].copy()
    diagnostics["actual"] = y_test.to_numpy()
    diagnostics["predicted"] = predictions
    diagnostics["absolute_error"] = (diagnostics["actual"] - diagnostics["predicted"]).abs()
    print("\nDirectional accuracy by symbol:")
    for symbol, group in diagnostics.groupby("symbol"):
        score = np.mean(np.sign(group.actual) == np.sign(group.predicted))
        print(f"{symbol}: {score:.2%} ({len(group)} observations)")

    plt.figure(figsize=(9, 6))
    plt.scatter(y_test, predictions, alpha=0.35)
    low = min(float(y_test.min()), float(predictions.min()))
    high = max(float(y_test.max()), float(predictions.max()))
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual next-session open-to-close return")
    plt.ylabel("Predicted next-session open-to-close return")
    plt.title("Actual vs. Predicted Next-Session Intraday Returns")
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png")
    plt.close()

    coef = pd.DataFrame({"feature": FEATURES, "coefficient": model.coef_})
    coef = coef.sort_values("coefficient", key=lambda s: s.abs())
    plt.figure(figsize=(10, 7))
    plt.barh(coef.feature, coef.coefficient)
    plt.xlabel("Standardized coefficient")
    plt.title("Linear Regression Feature Coefficients")
    plt.tight_layout()
    plt.savefig("feature_coefficients.png")
    plt.close()

    joblib.dump({"model": model, "scaler": scaler, "features": FEATURES,
                 "target": TARGET, "horizon": "next_session_open_to_close"}, MODEL_FILE)
    print(f"Saved model to {MODEL_FILE}")


if __name__ == "__main__":
    main()
