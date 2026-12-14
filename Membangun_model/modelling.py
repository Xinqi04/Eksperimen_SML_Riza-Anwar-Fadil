"""Basic Random Forest experiment with local MLflow autologging."""

from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "bbca_preprocessing.csv"
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "BBCA - Basic Random Forest"
TEST_RATIO = 0.20
FORECAST_GAP = 1


def load_dataset():
    df = pd.read_csv(DATASET_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    X = df.drop(columns=["Date", "Target"]).astype("float64")
    y = df["Target"].astype("float64")
    split_idx = int(len(df) * (1 - TEST_RATIO))

    return (
        X.iloc[: split_idx - FORECAST_GAP],
        X.iloc[split_idx:],
        y.iloc[: split_idx - FORECAST_GAP],
        y.iloc[split_idx:],
    )


def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2_score": r2_score(y_true, y_pred),
        "mape": mean_absolute_percentage_error(y_true, y_pred) * 100,
    }


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    X_train, X_test, y_train, y_test = load_dataset()

    # This file is the Basic experiment. Autologging records the input dataset,
    # estimator parameters, fitted model, signature, and standard artifacts.
    mlflow.sklearn.autolog(
        log_input_examples=True,
        log_model_signatures=True,
        log_models=True,
    )

    with mlflow.start_run(run_name="Random-Forest-Basic") as run:
        model = RandomForestRegressor(random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = calculate_metrics(y_test, predictions)
        baseline_metrics = calculate_metrics(y_test, X_test["Close"])

        # Autolog records estimator information; these are the explicit
        # assignment metrics for an apples-to-apples baseline comparison.
        mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})
        mlflow.log_metrics(
            {f"baseline_{name}": value for name, value in baseline_metrics.items()}
        )

        print("Training dataset:", X_train.shape)
        print("Testing dataset :", X_test.shape)
        print("\nEvaluation Results")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")
        print(f"Baseline MAE: {baseline_metrics['mae']:.4f}")
        print(f"Run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()
