import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from pipelines.train_models import (
    load_training_data,
    inspect_training_data,
    prepare_training_data,
    split_data,
    train_classical_models,
    train_sarimax
)


def main():
    df = load_training_data()
    df = inspect_training_data(df)
    df, target_columns = prepare_training_data(df)

    train_df, val_df, _ = split_data(df)

    # Match the 273 LSTM validation samples
    aligned_val_df = val_df.iloc[:273].copy()
    print("\nAligned validation rows:", len(aligned_val_df))

    # Train and evaluate classical models
    model_results = train_classical_models(
        train_df, aligned_val_df, target_columns
    )

    sarimax_results = train_sarimax(
        train_df, aligned_val_df, target_columns
    )

    # Naive baseline on the same rows
    baseline_results = {}

    for target in target_columns:
        actual_column = target.replace("target_", "")
        actual = aligned_val_df[target].to_numpy()
        predicted = aligned_val_df[actual_column].to_numpy()

        
        if "wind_direction" in target:
            errors = (predicted - actual + 180) % 360 - 180
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(errors ** 2))
            r2 = float("nan")
        else:
            mae = mean_absolute_error(actual, predicted)
            rmse = np.sqrt(mean_squared_error(actual, predicted))
            r2 = r2_score(actual, predicted)

        baseline_results[target] = {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }


    records = []

    for model_name, targets in model_results.items():
        for target, scores in targets.items():
            records.append({
                "Model": model_name,
                "Target": target,
                **scores
            })

    for target, scores in sarimax_results.items():
        records.append({
            "Model": "SARIMAX",
            "Target": target,
            **scores
        })

    for target, scores in baseline_results.items():
        records.append({
            "Model": "Naive Baseline",
            "Target": target,
            **scores
        })

    # Add corrected LSTM validation scores
    lstm_df = pd.read_csv("reports/lstm_validation_aligned.csv")

    mapping = {
        "AQI": "target_aqi",
        "Temperature": "target_temperature_c",
        "Precipitation": "target_precipitation_mm",
        "Precipitation Probability": "target_precipitation_probability_percent",
        "Humidity": "target_humidity_percent",
        "UV": "target_uv_index",
        "Wind Speed": "target_wind_speed_mps",
        "Wind Direction": "target_wind_direction_degrees"
    }

    for _, row in lstm_df.iterrows():
        records.append({
            "Model": "LSTM",
            "Target": mapping[row["Metric"]],
            "MAE": row["MAE"],
            "RMSE": row["RMSE"],
            "R2": row["R2"]
        })

    comparison = pd.DataFrame(records)

    output_path = Path("reports/aligned_model_comparison.csv")
    output_path.parent.mkdir(exist_ok=True)

    comparison.to_csv(output_path, index=False)

    print("\n--- Aligned Model Comparison ---")
    print(
        comparison.sort_values(["Target", "RMSE"])
        .to_string(index=False)
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()