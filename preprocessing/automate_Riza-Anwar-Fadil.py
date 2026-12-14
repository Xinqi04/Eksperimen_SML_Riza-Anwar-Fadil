
import pandas as pd
import numpy as np
from pathlib import Path


def preprocess_data(input_path):
    # 1. Load dataset
    df = pd.read_csv(input_path)
    df_processed = df.copy()

    print(f"Original dataset: {df.shape}")

    # 2. Data type conversion
    df_processed["Date"] = pd.to_datetime(
        df_processed["Date"],
        errors="coerce"
    )

    numeric_columns = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    for column in numeric_columns:
        df_processed[column] = pd.to_numeric(
            df_processed[column],
            errors="coerce"
        )

    # 3. Missing value handling
    df_processed = df_processed.replace(
        [np.inf, -np.inf], np.nan
    )

    df_processed = df_processed.dropna(
        subset=["Date"] + numeric_columns
    )

    # 4. Duplicate removal
    df_processed = df_processed.drop_duplicates()

    if df_processed["Date"].duplicated().any():
        raise ValueError(
            "Conflicting duplicate trading dates."
        )

    # 5. Chronological sorting
    df_processed = df_processed.sort_values(
        "Date"
    ).reset_index(drop=True)

    # 6. OHLC correction
    original_high = df_processed["High"].copy()
    original_low = df_processed["Low"].copy()

    df_processed["High"] = df_processed[
        ["Open", "High", "Close"]
    ].max(axis=1)

    df_processed["Low"] = df_processed[
        ["Open", "Low", "Close"]
    ].min(axis=1)

    corrected = (
        (original_high != df_processed["High"]) |
        (original_low != df_processed["Low"])
    )

    print(f"Corrected OHLC rows: {corrected.sum()}")

    invalid_ohlc = (
        (df_processed["High"] < df_processed["Open"]) |
        (df_processed["High"] < df_processed["Close"]) |
        (df_processed["Low"] > df_processed["Open"]) |
        (df_processed["Low"] > df_processed["Close"]) |
        (df_processed["High"] < df_processed["Low"])
    )

    assert not invalid_ohlc.any()

    # 7. Zero volume handling
    df_processed["Zero_Volume"] = (
        df_processed["Volume"] == 0
    ).astype(int)

    # 8. Feature engineering - Trend
    df_processed["SMA_5"] = (
        df_processed["Close"].rolling(window=5).mean()
    )

    df_processed["SMA_20"] = (
        df_processed["Close"].rolling(window=20).mean()
    )

    df_processed["EMA_12"] = (
        df_processed["Close"]
        .ewm(span=12, adjust=False)
        .mean()
    )

    # 9. Feature engineering - Lag
    df_processed["Lag_1"] = (
        df_processed["Close"].shift(1)
    )

    df_processed["Lag_2"] = (
        df_processed["Close"].shift(2)
    )

    df_processed["Lag_3"] = (
        df_processed["Close"].shift(3)
    )

    # 10. Feature engineering - Momentum
    df_processed["Return_1d"] = (
        df_processed["Close"].pct_change(
            fill_method=None
        )
    )

    # 11. Feature engineering - Volatility
    df_processed["Volatility_20"] = (
        df_processed["Return_1d"]
        .rolling(window=20)
        .std()
    )

    df_processed["Daily_Range"] = (
        df_processed["High"] - df_processed["Low"]
    )

    # 12. Feature engineering - Volume
    df_processed["Volume_SMA_5"] = (
        df_processed["Volume"]
        .rolling(window=5)
        .mean()
    )

    # 13. Target generation
    df_processed["Target"] = (
        df_processed["Close"].shift(-1)
    )

    # 14. Remove incomplete observations
    df_processed = (
        df_processed.dropna()
        .reset_index(drop=True)
    )

    # 15. Final validation
    feature_columns = [
        column for column in df_processed.columns
        if column not in ["Date", "Target"]
    ]

    assert not df_processed.empty
    assert df_processed.isnull().sum().sum() == 0
    assert df_processed.duplicated().sum() == 0
    assert df_processed["Date"].is_monotonic_increasing
    assert df_processed["Date"].is_unique

    assert np.isfinite(
        df_processed[feature_columns + ["Target"]]
        .to_numpy()
    ).all()

    print("Dataset validation passed.")
    print(f"Processed dataset: {df_processed.shape}")

    return df_processed


def main():
    base_dir = Path(__file__).resolve().parent

    input_path = base_dir.parent / "bbca_raw.csv"
    output_path = base_dir / "bbca_preprocessing.csv"

    df_processed = preprocess_data(input_path)

    df_processed.to_csv(output_path, index=False)

    print(f"Dataset saved to: {output_path}")


if __name__ == "__main__":
    main()
