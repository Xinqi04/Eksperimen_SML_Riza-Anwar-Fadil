"""Time-series Random Forest tuning with manual local MLflow tracking.

Run this only after starting the local tracking server:
    mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
"""

from itertools import product
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import TimeSeriesSplit


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "bbca_preprocessing.csv"
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "BBCA - Random Forest Tuning"
TEST_RATIO = 0.20
CV_SPLITS = 5
FORECAST_GAP = 1
RANDOM_STATE = 42


class DeltaRandomForestRegressor(BaseEstimator, RegressorMixin):
    """Forecast next-day price by learning the change from today's close."""

    def __init__(
        self,
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=1,
        max_features=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        target_change = np.asarray(y, dtype=float) - X["Close"].to_numpy(dtype=float)
        self.model_.fit(X, target_change)
        return self

    def predict(self, X):
        return X["Close"].to_numpy(dtype=float) + self.model_.predict(X)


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


def parameter_grid():
    """A compact, reproducible grid appropriate for a local experiment."""
    options = {
        "n_estimators": [200],
        "max_depth": [None, 12],
        "min_samples_leaf": [1, 5],
        "max_features": [0.7, 1.0],
    }
    keys = list(options)
    return [dict(zip(keys, values)) for values in product(*(options[key] for key in keys))]


def walk_forward_metrics(params, X, y):
    """Return mean validation metrics from expanding, future-only folds."""
    splitter = TimeSeriesSplit(n_splits=CV_SPLITS, gap=FORECAST_GAP)
    fold_metrics = []

    for train_idx, valid_idx in splitter.split(X):
        model = DeltaRandomForestRegressor(**params)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions = model.predict(X.iloc[valid_idx])
        fold_metrics.append(calculate_metrics(y.iloc[valid_idx], predictions))

    return {
        metric: float(np.mean([result[metric] for result in fold_metrics]))
        for metric in fold_metrics[0]
    }


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    X_train, X_test, y_train, y_test = load_dataset()
    trials = []

    # No mlflow.autolog() is used: every parameter, metric, artifact and model
    # below is explicitly logged.
    with mlflow.start_run(run_name="random-forest-time-series-tuning") as parent_run:
        # This is the manual equivalent of the input-dataset lineage that
        # sklearn autologging normally records in the MLflow UI.
        training_data = mlflow.data.from_pandas(
            pd.concat([X_train, y_train.rename("Target")], axis=1),
            source=str(DATASET_PATH),
            name="bbca_preprocessing_train",
        )
        test_data = mlflow.data.from_pandas(
            pd.concat([X_test, y_test.rename("Target")], axis=1),
            source=str(DATASET_PATH),
            name="bbca_preprocessing_test",
        )
        mlflow.log_input(training_data, context="training")
        mlflow.log_input(test_data, context="test")
        mlflow.log_params(
            {
                "model_family": "RandomForestRegressor",
                "target": "next_day_close",
                "target_transformation": "next_day_close - current_close",
                "test_ratio": TEST_RATIO,
                "cv_strategy": "TimeSeriesSplit",
                "cv_splits": CV_SPLITS,
                "forecast_gap": FORECAST_GAP,
                "random_state": RANDOM_STATE,
            }
        )

        for trial_number, params in enumerate(parameter_grid(), start=1):
            cv_metrics = walk_forward_metrics(params, X_train, y_train)
            trial = {"trial": trial_number, **params, **cv_metrics}
            trials.append(trial)

            with mlflow.start_run(
                run_name=f"rf-trial-{trial_number}", nested=True
            ):
                mlflow.log_params({"trial": trial_number, **params})
                mlflow.log_metrics({f"cv_{name}": value for name, value in cv_metrics.items()})

        results = pd.DataFrame(trials).sort_values("mae").reset_index(drop=True)
        best = results.iloc[0].to_dict()
        best_params = {
            "n_estimators": int(best["n_estimators"]),
            "max_depth": None if pd.isna(best["max_depth"]) else int(best["max_depth"]),
            "min_samples_leaf": int(best["min_samples_leaf"]),
            "max_features": float(best["max_features"]),
        }

        final_model = DeltaRandomForestRegressor(**best_params)
        final_model.fit(X_train, y_train)
        train_metrics = calculate_metrics(y_train, final_model.predict(X_train))
        test_metrics = calculate_metrics(y_test, final_model.predict(X_test))
        baseline_metrics = calculate_metrics(y_test, X_test["Close"])

        mlflow.log_params({f"best_{name}": value for name, value in best_params.items()})
        mlflow.log_metrics({f"best_cv_{name}": best[name] for name in train_metrics})
        mlflow.log_metrics({f"train_{name}": value for name, value in train_metrics.items()})
        mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})
        mlflow.log_metrics(
            {f"baseline_{name}": value for name, value in baseline_metrics.items()}
        )
        mlflow.log_dict(trials, "tuning_results.json")

        signature = infer_signature(X_train.head(5), final_model.predict(X_train.head(5)))
        mlflow.sklearn.log_model(
            sk_model=final_model,
            artifact_path="model",
            signature=signature,
            input_example=X_train.head(5),
        )

        print("Training dataset:", X_train.shape)
        print("Testing dataset :", X_test.shape)
        print("Best parameters:", best_params)
        print(f"Best CV MAE: {best['mae']:.4f}")
        print("\nFinal test metrics")
        for name, value in test_metrics.items():
            print(f"{name}: {value:.4f}")
        print(f"Baseline MAE: {baseline_metrics['mae']:.4f}")
        print(f"Parent run ID: {parent_run.info.run_id}")


if __name__ == "__main__":
    main()
