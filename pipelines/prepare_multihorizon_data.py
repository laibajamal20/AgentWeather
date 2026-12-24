
import json
from pathlib import Path

import numpy as np

from pipelines.train_models import load_training_data


def main():

    print("Loading historical data from Hopsworks...")

    df = load_training_data()
    df = df.sort_values("timestamp").reset_index(drop=True)

    metadata_path = Path("models/model_metadata.json")

    with open(metadata_path, "r") as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]

    target_columns = [
        "aqi",
        "temperature_c",
        "precipitation_mm",
        "precipitation_probability_percent",
        "humidity_percent",
        "uv_index",
        "wind_speed_mps",
        "wind_direction_degrees"
    ]

    required_columns = feature_columns + target_columns

    df = df.dropna(subset=required_columns).reset_index(drop=True)

    X = df[feature_columns].to_numpy(dtype=np.float32)
    y = df[target_columns].to_numpy(dtype=np.float32)

    sequence_length = 24
    forecast_horizon = 24

    n = len(df)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    X_train, y_train = [], []
    X_val, y_val = [], []
    X_test, y_test = [], []

    print("\nCreating multi-horizon sequences...")

    for i in range(sequence_length, n - forecast_horizon + 1):

        x_sequence = X[i - sequence_length:i]
        y_sequence = y[i:i + forecast_horizon]

        # Assign samples according to their forecast period.
        if i + forecast_horizon <= train_end:
            X_train.append(x_sequence)
            y_train.append(y_sequence)

        elif i >= train_end and i + forecast_horizon <= val_end:
            X_val.append(x_sequence)
            y_val.append(y_sequence)

        elif i >= val_end and i + forecast_horizon <= n:
            X_test.append(x_sequence)
            y_test.append(y_sequence)

    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.float32)

    X_val = np.array(X_val, dtype=np.float32)
    y_val = np.array(y_val, dtype=np.float32)

    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.float32)

    print("\n--- Multi-Horizon Dataset ---")

    print("Features:", len(feature_columns))
    print("Targets:", len(target_columns))

    print("Training:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Testing:", X_test.shape, y_test.shape)

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "multihorizon_dataset.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test
    )

    output_metadata = {
        "feature_columns": feature_columns,
        "target_columns": target_columns,
        "sequence_length": sequence_length,
        "forecast_horizon": forecast_horizon,
        "forecast_interval": "1 hour",
        "dataset_records": len(df)
    }

    with open(
        output_dir / "multihorizon_metadata.json", "w"
    ) as file:
        json.dump(output_metadata, file, indent=4)

    print("\nDataset saved successfully.")
    print("Location:", output_dir)


if __name__ == "__main__":
    main()
