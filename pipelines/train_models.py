
import pandas as pd

from config.hopsworks_client import get_feature_store


# Hopsworks Feature Group configuration
FEATURE_GROUP_NAME = "weather_features"
FEATURE_GROUP_VERSION = 1


def load_training_data():
    """Load historical training data from Hopsworks."""

    feature_store = get_feature_store()

    feature_group = feature_store.get_feature_group(
        name=FEATURE_GROUP_NAME,
        version=FEATURE_GROUP_VERSION
    )

    print("\nAvailable Hopsworks features:")
    print([feature.name for feature in feature_group.columns])
    print("Retrieving training data from Hopsworks...")

    all_columns = [feature.name for feature in feature_group.columns]

    target_columns = [
        col for col in all_columns
    if col.startswith("target_")
   ]

    feature_columns = [
        col for col in all_columns
    if col not in ["city", "timestamp"] and not col.startswith("target_")
   ]

    selected_columns = ["city", "timestamp"] + feature_columns + target_columns

    df = feature_group.select(selected_columns).read()

    print(f"Retrieved {len(df)} records.")
    print(f"Dataset shape: {df.shape}")

    return df


def inspect_training_data(df):
    """Sort and inspect the historical dataset."""

    df = df.sort_values("timestamp").reset_index(drop=True)

    print("\n--- Dataset Overview ---")
    print(f"Total records: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    print("\n--- Time Intervals ---")
    intervals = df["timestamp"].diff().value_counts()
    print(intervals.head(10))

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "No missing values.")

    print("\n--- Target Columns ---")
    targets = [col for col in df.columns if col.startswith("target_")]
    print(targets)

    return df


def prepare_training_data(df):
    df = df.sort_values("timestamp").reset_index(drop=True)

    target_columns = [
        col for col in df.columns
        if col.startswith("target_") and col != "target_timestamp"
    ]

    df = df.dropna(subset=target_columns)

    print(f"Training records available: {len(df)}")

    return df, target_columns

def split_data(df):
    n = len(df)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end - 24]
    val_df = df.iloc[train_end:val_end - 24]
    test_df = df.iloc[val_end:]

    print("\n--- Chronological Split ---")
    print(f"Training: {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Testing: {len(test_df)}")

    return train_df, val_df, test_df


def evaluate_naive_baseline(df, target_columns):
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    results = {}

    for target in target_columns:
        actual_column = target.replace("target_", "")

        actual = df[target]
        predicted = df[actual_column]

        results[target] = {
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
            "R2": r2_score(actual, predicted)
        }

    return results


def train_classical_models(train_df, val_df, target_columns):
    import numpy as np
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    feature_columns = [
      col for col in train_df.columns
      if col not in ["city", "timestamp"]
      and not col.startswith("target_")
   ]

    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]

    models = {
        "Ridge": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=1.0)
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )
        )
    }

    results = {}

    for model_name, model in models.items():
        results[model_name] = {}

        for target in target_columns:
            y_train = train_df[target]
            y_val = val_df[target]

            model.fit(X_train, y_train)
            predictions = model.predict(X_val)

            results[model_name][target] = {
                "MAE": mean_absolute_error(y_val, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_val, predictions)),
                "R2": r2_score(y_val, predictions)
            }

    return results



def train_sarimax(train_df, val_df, target_columns):
    import numpy as np
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )

    results = {}

    print("\nTraining SARIMAX for all forecasting targets...")

    for target in target_columns:
        print(f"\nTraining SARIMAX: {target}")

        try:
            model = SARIMAX(
                train_df[target].astype(float),
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, 24),
                enforce_stationarity=False,
                enforce_invertibility=False
            )

            fitted_model = model.fit(disp=False)

            forecast_steps = 24 + len(val_df)
            forecast = fitted_model.forecast(
                steps=forecast_steps
            )

            predictions = np.asarray(forecast)[24:]
            actual = val_df[target].to_numpy(dtype=float)

            results[target] = {
                "MAE": mean_absolute_error(actual, predictions),
                "RMSE": np.sqrt(
                    mean_squared_error(actual, predictions)
                ),
                "R2": (
                    r2_score(actual, predictions)
                    if len(np.unique(actual)) > 1
                    else float("nan")
                )
            }

            print(
                f"MAE: {results[target]['MAE']:.4f}, "
                f"RMSE: {results[target]['RMSE']:.4f}, "
                f"R2: {results[target]['R2']:.4f}"
            )

        except Exception as error:
            print(f"SARIMAX failed for {target}: {error}")

    return results


def save_model_comparison(model_results, baseline_results, sarimax_results):
    from pathlib import Path

    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

    records = []

    # Baseline results
    for target, scores in baseline_results.items():
        records.append({
            "Model": "Naive Baseline",
            "Target": target,
            **scores,
            "Evaluation Split": "Validation"
        })

    # Ridge and Random Forest
    for model_name, targets in model_results.items():
        for target, scores in targets.items():
            records.append({
                "Model": model_name,
                "Target": target,
                **scores,
                "Evaluation Split": "Validation"
            })

    # SARIMAX results for all targets
    for target, scores in sarimax_results.items():
        records.append({
            "Model": "SARIMAX",
            "Target": target,
            **scores,
            "Evaluation Split": "Validation"
        })

    # Corrected LSTM validation results
lstm_path = Path("reports/lstm_validation_results.csv")

if lstm_path.exists():
    lstm_df = pd.read_csv(lstm_path)

    target_mapping = {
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
            "Target": target_mapping[row["Metric"]],
            "MAE": row["MAE"],
            "RMSE": row["RMSE"],
            "R2": row["R2"],
            "Evaluation Split": "Validation (24th forecast hour)"
        })
    comparison_df = pd.DataFrame(records)

    comparison_df.to_csv(
        output_dir / "model_comparison_results.csv",
        index=False
    )

    print("\n--- Consolidated Model Comparison ---")
    print(comparison_df.to_string(index=False))

    print("\nSaved to models/model_comparison_results.csv")

if __name__ == "__main__":
    df = load_training_data()
    df = inspect_training_data(df)
    df, target_columns = prepare_training_data(df)

    train_df, val_df, test_df = split_data(df)

    baseline_results = evaluate_naive_baseline(
        val_df, target_columns
    )

    print("\n--- Training Classical Models ---")

    model_results = train_classical_models(
        train_df, val_df, target_columns
    )

    print("\n--- Training SARIMAX ---")

    sarimax_results = train_sarimax(
    train_df, val_df, target_columns
)
    save_model_comparison(
        model_results,
        baseline_results,
        sarimax_results
    )
