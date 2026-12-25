
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pipelines.train_models import (
    load_training_data,
    inspect_training_data,
    prepare_training_data,
    split_data,
    train_classical_models
)


def calculate_scores(actual, predicted, circular=False):
    if circular:
        errors = (predicted - actual + 180) % 360 - 180
        return {
            "MAE": np.mean(np.abs(errors)),
            "RMSE": np.sqrt(np.mean(errors ** 2)),
            "R2": float("nan")
        }

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


def main():
    # Load and split original data
    df = load_training_data()
    df = inspect_training_data(df)
    df, target_columns = prepare_training_data(df)

    train_df, _, test_df = split_data(df)

    # Align classical and LSTM test samples
    test_df = test_df.iloc[:297].copy()
    print("\nAligned test rows:", len(test_df))

    records = []

    # Classical models
    classical_results = train_classical_models(
        train_df, test_df, target_columns
    )

    for model_name, targets in classical_results.items():
        for target, scores in targets.items():
            records.append({
                "Model": model_name,
                "Target": target,
                **scores
            })

    # Naive baseline
    for target in target_columns:
        actual = test_df[target].to_numpy(dtype=float)
        predicted = test_df[
            target.replace("target_", "")
        ].to_numpy(dtype=float)

        records.append({
            "Model": "Naive Baseline",
            "Target": target,
            **calculate_scores(
                actual,
                predicted,
                circular="wind_direction" in target
            )
        })

    # Load existing LSTM and scalers
    data = np.load("data/processed/multihorizon_dataset.npz")

    X_test = data["X_test"]
    y_test = data["y_test"]

    model = load_model(
        "models/agentweather_multihorizon.keras",
        compile=False
    )

    x_scaler = joblib.load("models/multihorizon_x_scaler.pkl")
    y_scaler = joblib.load("models/multihorizon_y_scaler.pkl")

    # Predict and reverse target scaling
    X_scaled = x_scaler.transform(
        X_test.reshape(-1, X_test.shape[-1])
    ).reshape(X_test.shape)

    predictions = model.predict(X_scaled, verbose=0)

    predictions = y_scaler.inverse_transform(
        predictions.reshape(-1, predictions.shape[-1])
    ).reshape(predictions.shape)

    # Align LSTM's 24-hour horizon with classical 24-hour targets
    pred_24 = predictions[1:298, -1, :]
    actual_24 = y_test[1:298, -1, :]

    metric_names = [
        "target_aqi",
        "target_temperature_c",
        "target_precipitation_mm",
        "target_precipitation_probability_percent",
        "target_humidity_percent",
        "target_uv_index",
        "target_wind_speed_mps"
    ]

    for i, target in enumerate(metric_names):
        records.append({
            "Model": "LSTM",
            "Target": target,
            **calculate_scores(actual_24[:, i], pred_24[:, i])
        })

    # Decode wind direction from sine and cosine
    predicted_direction = (
        np.degrees(
            np.arctan2(pred_24[:, 7], pred_24[:, 8])
        ) % 360
    )

    actual_direction = actual_24[:, 7] % 360

    records.append({
        "Model": "LSTM",
        "Target": "target_wind_direction_degrees",
        **calculate_scores(
            actual_direction,
            predicted_direction,
            circular=True
        )
    })

    # Save results
    comparison = pd.DataFrame(records)

    output_path = Path("reports/test_model_comparison.csv")
    output_path.parent.mkdir(exist_ok=True)

    comparison.to_csv(output_path, index=False)

    print("\n--- Test Set Model Comparison ---")
    print(
        comparison.sort_values(
            ["Target", "RMSE"]
        ).to_string(index=False)
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
