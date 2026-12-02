import sqlite3
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

DATABASE = "regression_data.db"
MODEL_FILE = "linear_regression_model.joblib"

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

TARGET = "future_return"


def load_data():
    conn = sqlite3.connect(DATABASE)

    train_df = pd.read_sql_query(
        "SELECT * FROM training_examples",
        conn,
    )

    test_df = pd.read_sql_query(
        "SELECT * FROM testing_examples",
        conn,
    )

    conn.close()

    return train_df, test_df


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions,
        )
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    directional_accuracy = np.mean(np.sign(predictions) == np.sign(y_test))

    correlation = np.corrcoef(
        predictions,
        y_test,
    )[0, 1]

    baseline_predictions = np.zeros(len(y_test))

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions,
    )

    print("\nModel Evaluation")
    print("----------------------------")
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R²: {r2:.6f}")
    print(f"Directional accuracy: " f"{directional_accuracy:.2%}")
    print(f"Prediction correlation: {correlation:.6f}")
    print(f"Zero-return baseline MAE: {baseline_mae:.6f}")

    return predictions


def create_charts(y_test, predictions, model):
    # Actual versus predicted returns
    plt.figure(figsize=(10, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.4,
    )

    minimum = min(
        float(np.min(y_test)),
        float(np.min(predictions)),
    )

    maximum = max(
        float(np.max(y_test)),
        float(np.max(predictions)),
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
    )

    plt.xlabel("Actual Future Return")
    plt.ylabel("Predicted Future Return")
    plt.title("Actual vs. Predicted Returns")
    plt.tight_layout()

    plt.savefig("actual_vs_predicted.png")
    plt.close()

    # Standardized feature coefficients
    coefficients = pd.DataFrame(
        {
            "feature": FEATURES,
            "coefficient": model.coef_,
        }
    )

    coefficients = coefficients.sort_values(
        "coefficient",
        key=lambda series: series.abs(),
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        coefficients["feature"],
        coefficients["coefficient"],
    )

    plt.xlabel("Standardized Coefficient")
    plt.title("Linear Regression Feature Coefficients")
    plt.tight_layout()

    plt.savefig("feature_coefficients.png")
    plt.close()


def main():
    print("Loading training and testing data...")

    train_df, test_df = load_data()

    if train_df.empty or test_df.empty:
        raise ValueError("Training or testing data is empty.")

    X_train = train_df[FEATURES].astype(float)
    y_train = train_df[TARGET].astype(float)

    X_test = test_df[FEATURES].astype(float)
    y_test = test_df[TARGET].astype(float)

    # Fit the scaler only on training data.
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    print("Training linear regression model...")

    # Ordinary multiple linear regression.
    model = LinearRegression()

    model.fit(
        X_train_scaled,
        y_train,
    )

    print("Training completed.")

    predictions = evaluate_model(
        model,
        X_test_scaled,
        y_test,
    )

    # Additional diagnostics
    diagnostics = test_df[["symbol", "ts_utc", "close"]].copy()

    diagnostics["actual"] = y_test.to_numpy()
    diagnostics["predicted"] = predictions

    diagnostics["error"] = diagnostics["actual"] - diagnostics["predicted"]

    diagnostics["absolute_error"] = diagnostics["error"].abs()

    print("\nActual Return Distribution")
    print("----------------------------")
    print(
        diagnostics["actual"].describe(
            percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
        )
    )

    print("\nPredicted Return Distribution")
    print("----------------------------")
    print(diagnostics["predicted"].describe())

    print("\nPerformance By Symbol")
    print("----------------------------")

    for symbol, group in diagnostics.groupby("symbol"):

        symbol_mae = mean_absolute_error(
            group["actual"],
            group["predicted"],
        )

        symbol_rmse = np.sqrt(
            mean_squared_error(
                group["actual"],
                group["predicted"],
            )
        )

        symbol_direction = np.mean(
            np.sign(group["actual"]) == np.sign(group["predicted"])
        )

        print(f"\n{symbol}")
        print(f"MAE: {symbol_mae:.6f}")
        print(f"RMSE: {symbol_rmse:.6f}")
        print(f"Directional accuracy: {symbol_direction:.2%}")

    print("\n10 Largest Prediction Errors")
    print("----------------------------")

    print(
        diagnostics.nlargest(
            10,
            "absolute_error",
        )[
            [
                "symbol",
                "ts_utc",
                "close",
                "actual",
                "predicted",
                "absolute_error",
            ]
        ].to_string(index=False)
    )

    print("\nFeature Coefficients")
    print("----------------------------")

    for feature, coefficient in zip(
        FEATURES,
        model.coef_,
    ):
        print(f"{feature}: {coefficient:.8f}")

    print(f"\nIntercept: {model.intercept_:.8f}")

    print("\nSaving model...")

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": FEATURES,
        },
        MODEL_FILE,
    )

    print(f"Model saved to {MODEL_FILE}")

    create_charts(
        y_test,
        predictions,
        model,
    )

    print("Charts saved.")
    print("Model training completed.")


if __name__ == "__main__":
    main()
