
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from config.hopsworks_client import connect_to_hopsworks
from pipelines.train_models import (
    load_training_data,
    prepare_training_data,
    split_data,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "champion_artifacts"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

champions = pd.read_csv(REPORT_DIR / "model_champions.csv")

# Only these two champions need new trained artifacts.
selected_models = {
    "humidity_percent": {
        "target": "target_humidity_percent",
        "name": "agentweather_ridge_humidity",
        "family": "Ridge",
    },
    "precipitation_probability_percent": {
        "target": "target_precipitation_probability_percent",
        "name": "agentweather_random_forest_precipitation_probability",
        "family": "Random Forest",
    },
}

print("Loading training data...")
df = load_training_data()
df, target_columns = prepare_training_data(df)
train_df, val_df, test_df = split_data(df)

feature_columns = [
    col for col in train_df.columns
    if col not in ["city", "timestamp"]
    and not col.startswith("target_")
]

X_train = train_df[feature_columns]

print("\nConnecting to Hopsworks...")
project = connect_to_hopsworks()
registry = project.get_model_registry()

manifest = []

for metric, config in selected_models.items():

    target = config["target"]
    champion = champions.loc[
        champions["Metric"] == metric
    ].iloc[0]

    if str(champion["Selected Model"]).strip().lower() != str(config["family"]).strip().lower():      
          raise ValueError(
            f"Champion mismatch for {metric}: "
            f"{champion['Selected Model']}"
        )

    if config["family"] == "Ridge":
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=1.0),
        )
    else:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
        )

    print(f"\nTraining {config['name']}...")
    model.fit(X_train, train_df[target])

    model_path = MODEL_DIR / f"{metric}.joblib"
    joblib.dump(model, model_path)

    metrics = {
        "validation_mae": float(champion["Validation MAE"]),
        "validation_rmse": float(champion["Validation RMSE"]),
        "validation_r2": float(champion["Validation R2"]),
    }

    registered = registry.sklearn.create_model(
        name=config["name"],
        metrics=metrics,
        description=(
            f"AgentWeather Karachi 24-hour forecasting champion "
            f"for {metric}. Selected using chronological "
            f"validation RMSE."
        ),
    )

    registered.save(str(model_path))

    print("Registered:", registered.name)
    print("Version:", registered.version)

    manifest.append({
        "metric": metric,
        "selected_model": config["family"],
        "registry_name": registered.name,
        "registry_version": registered.version,
        "validation_metrics": metrics,
        "artifact": str(model_path.relative_to(BASE_DIR)),
        "selection_metric": "validation_rmse",
    })


# Record existing LSTM registration without creating a duplicate.
lstm_metrics = champions[
    champions["Selected Model"] == "LSTM"
]

for _, row in lstm_metrics.iterrows():
    manifest.append({
        "metric": row["Metric"],
        "selected_model": "LSTM",
        "registry_name": "agentweather_multihorizon_lstm",
        "registry_version": 1,
        "validation_metrics": {
            "MAE": float(row["Validation MAE"]),
            "RMSE": float(row["Validation RMSE"]),
            "R2": float(row["Validation R2"]),
        },
        "selection_metric": "validation_rmse",
    })


# Record naive baseline champions as forecasting strategies.
for _, row in champions[
    champions["Selected Model"] == "Naive Baseline"
].iterrows():
    manifest.append({
        "metric": row["Metric"],
        "selected_model": "Naive Baseline",
        "registry_name": None,
        "registry_version": None,
        "validation_metrics": {
            "MAE": float(row["Validation MAE"]),
            "RMSE": float(row["Validation RMSE"]),
            "R2": (
                None if pd.isna(row["Validation R2"])
                else float(row["Validation R2"])
            ),
        },
        "selection_metric": "validation_rmse",
        "implementation": "24-hour persistence baseline",
    })


manifest_path = REPORT_DIR / "champion_registry_manifest.json"

with open(manifest_path, "w") as file:
    json.dump(manifest, file, indent=4)

print("\nChampion registration completed.")
print("Manifest saved:", manifest_path)
