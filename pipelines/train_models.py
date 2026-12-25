
import pandas as pd

from config.hopsworks_client import get_feature_store

from pathlib import Path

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
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )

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
            actual = val_df[target].to_numpy(dtype=float)

            model.fit(X_train, y_train)
            predictions = model.predict(X_val)

            if "wind_direction" in target:
                errors = (predictions - actual + 180) % 360 - 180

                mae = np.mean(np.abs(errors))
                rmse = np.sqrt(np.mean(errors ** 2))
                r2 = float("nan")
            else:
                mae = mean_absolute_error(actual, predictions)
                rmse = np.sqrt(mean_squared_error(actual, predictions))
                r2 = r2_score(actual, predictions)

            results[model_name][target] = {
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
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
            forecast = fitted_model.forecast(steps=forecast_steps)

            predictions = np.asarray(forecast)[24:]
            actual = val_df[target].to_numpy(dtype=float)

            # Use circular error for wind direction
            if "wind_direction" in target:
                errors = (predictions - actual + 180) % 360 - 180
                mae = np.mean(np.abs(errors))
                rmse = np.sqrt(np.mean(errors ** 2))
                r2 = float("nan")
            else:
                mae = mean_absolute_error(actual, predictions)
                rmse = np.sqrt(mean_squared_error(actual, predictions))
                r2 = (
                    r2_score(actual, predictions)
                    if len(np.unique(actual)) > 1
                    else float("nan")
                )

            results[target] = {
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
            }

            print(
                f"MAE: {mae:.4f}, "
                f"RMSE: {rmse:.4f}, "
                f"R2: {r2:.4f}"
            )

            # Investigate identical SARIMAX and baseline scores
            if "precipitation_probability" in target:
                baseline = val_df[
                    target.replace("target_", "")
                ].to_numpy(dtype=float)

                print(
                    "SARIMAX predictions equal baseline:",
                    np.allclose(predictions, baseline)
                )
                print("SARIMAX first 5:", np.round(predictions[:5], 3))
                print("Baseline first 5:", np.round(baseline[:5], 3))

        except Exception as error:
            print(f"SARIMAX failed for {target}: {error}")

    return results


def save_model_comparison(model_results, baseline_results, sarimax_results):
    from pathlib import Path

    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

    records = []

    for target, scores in baseline_results.items():
        records.append({
            "Model": "Naive Baseline",
            "Target": target,
            **scores,
            "Evaluation Split": "Validation"
        })

    for model_name, targets in model_results.items():
        for target, scores in targets.items():
            records.append({
                "Model": model_name,
                "Target": target,
                **scores,
                "Evaluation Split": "Validation"
            })

    for target, scores in sarimax_results.items():
        records.append({
            "Model": "SARIMAX",
            "Target": target,
            **scores,
            "Evaluation Split": "Validation"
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
