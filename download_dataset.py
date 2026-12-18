
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf


# Configuration
BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "bbca_raw.csv"

TICKER = "BBCA.JK"
START_DATE = "2004-06-08"
TIMEZONE = ZoneInfo("Asia/Jakarta")

COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]


# Logging
def log(message, level="INFO"):
    timestamp = datetime.now(TIMEZONE).strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    print(f"[{timestamp} WIB] [{level}] {message}")


# Download dataset
def download_dataset():
    log(f"Downloading dataset: {TICKER}")

    df = yf.download(
        TICKER,
        start=START_DATE,
        interval="1d",
        auto_adjust=True,
        progress=False,
        multi_level_index=False
    )

    if df.empty:
        raise ValueError("Downloaded dataset is empty.")

    df = df.reset_index()
    df = df[COLUMNS]

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date").reset_index(drop=True)

    log("Dataset downloaded successfully.")

    return df


# Validate dataset
def validate_dataset(df):
    log("Validating raw dataset...")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.isnull().any().any():
        raise ValueError("Missing values detected.")

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")

    if not np.isfinite(df[COLUMNS[1:]].to_numpy()).all():
        raise ValueError("Non-finite values detected.")

    price_columns = ["Open", "High", "Low", "Close"]

    if (df[price_columns] <= 0).any().any():
        raise ValueError("Invalid stock price detected.")

    if (df["Volume"] < 0).any():
        raise ValueError("Negative volume detected.")

    if not df["Date"].is_monotonic_increasing:
        raise ValueError("Dataset is not chronologically sorted.")

    log("Raw dataset validation passed.", "SUCCESS")


# Update dataset
def update_dataset():
    new_df = download_dataset()

    # Drop incomplete rows (e.g. today's or holiday rows from yfinance)
    nan_rows = new_df[new_df.isnull().any(axis=1)]

    if not nan_rows.empty:
        dropped_dates = ", ".join(
            nan_rows["Date"].dt.strftime("%Y-%m-%d").tolist()
        )
        log(
            f"Dropped {len(nan_rows)} row(s) with missing values: "
            f"{dropped_dates}",
            "WARNING"
        )
        new_df = new_df.dropna().reset_index(drop=True)

    validate_dataset(new_df)

    if RAW_PATH.exists():
        old_df = pd.read_csv(
            RAW_PATH,
            parse_dates=["Date"]
        )

        old_df = old_df[COLUMNS]

        old_df = old_df.sort_values(
            "Date"
        ).reset_index(drop=True)

        # Ensure historical data is not lost
        if not old_df["Date"].isin(new_df["Date"]).all():
            raise ValueError(
                "Downloaded dataset is missing historical dates."
            )

        # Detect new observations
        new_dates = new_df.loc[
            ~new_df["Date"].isin(old_df["Date"])
        ]

        log(f"Previous rows: {len(old_df)}")
        log(f"Downloaded rows: {len(new_df)}")
        log(f"New observations: {len(new_dates)}")

        log(
            f"Previous latest date: "
            f"{old_df['Date'].max():%Y-%m-%d}"
        )

        log(
            f"Downloaded latest date: "
            f"{new_df['Date'].max():%Y-%m-%d}"
        )

        # Compare dataset dates
        same_dates = old_df["Date"].equals(
            new_df["Date"]
        )

        # Compare historical values
        same_values = same_dates and np.allclose(
            old_df[COLUMNS[1:]].to_numpy(dtype=float),
            new_df[COLUMNS[1:]].to_numpy(dtype=float),
            rtol=1e-6,
            atol=1e-8
        )

        if same_values:
            log("No significant dataset changes detected.")
            log("Dataset update skipped.")
            return False

        if len(new_dates) > 0:
            log(
                f"Detected {len(new_dates)} new observations."
            )
        else:
            log("Historical data changes detected.")

    else:
        log("Existing dataset not found.")
        log("Creating initial raw dataset.")

    # Save dataset using temporary file
    temp_path = RAW_PATH.with_suffix(".tmp")

    new_df.to_csv(temp_path, index=False)

    temp_path.replace(RAW_PATH)

    log(f"Total dataset rows: {len(new_df)}")

    log(
        f"Latest trading date: "
        f"{new_df['Date'].max():%Y-%m-%d}"
    )

    log(f"Dataset updated: {RAW_PATH}", "SUCCESS")

    return True


# GitHub Actions output
def set_github_output(updated):
    github_output = os.getenv("GITHUB_OUTPUT")

    if github_output:
        with open(
            github_output,
            "a",
            encoding="utf-8"
        ) as file:
            file.write(
                f"updated={str(updated).lower()}\n"
            )

        log(
            f"GitHub Actions output: "
            f"updated={str(updated).lower()}"
        )


# Main pipeline
def main():
    start_time = datetime.now(TIMEZONE)

    print("=" * 65)
    log("BBCA DATA INGESTION PIPELINE")
    print("=" * 65)

    try:
        updated = update_dataset()

        set_github_output(updated)

        if updated:
            log("Dataset update completed.", "SUCCESS")
        else:
            log("No dataset update required.")

    except Exception as error:
        log(f"Pipeline failed: {error}", "ERROR")
        raise

    finally:
        end_time = datetime.now(TIMEZONE)

        duration = (
            end_time - start_time
        ).total_seconds()

        print("-" * 65)
        log(f"Execution time: {duration:.2f} seconds")
        log("Pipeline finished.")
        print("=" * 65)


if __name__ == "__main__":
    main()
