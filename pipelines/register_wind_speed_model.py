
import json
from pathlib import Path

from config.hopsworks_client import connect_to_hopsworks

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "ridge_wind_speed.joblib"
METADATA_PATH = MODEL_DIR / "ridge_wind_speed_metadata.json"

# Load metadata
with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

# Ensure model beats baseline
if not metadata["beats_baseline_by_mae"]:
    raise ValueError("Model does not beat the naive baseline.")

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

# Connect directly to the Hopsworks project
print("Connecting to Hopsworks...")
project = connect_to_hopsworks()

# Access Model Registry
model_registry = project.get_model_registry()

# Prepare validation metrics
metrics = {
    "validation_mae": metadata["ridge_validation_metrics"]["MAE"],
    "validation_rmse": metadata["ridge_validation_metrics"]["RMSE"],
    "validation_r2": metadata["ridge_validation_metrics"]["R2"],
    "baseline_mae": metadata["naive_baseline_validation_metrics"]["MAE"],
    "baseline_rmse": metadata["naive_baseline_validation_metrics"]["RMSE"],
    "baseline_r2": metadata["naive_baseline_validation_metrics"]["R2"]
}

# Register model
registered_model = model_registry.sklearn.create_model(
    name="agentweather_ridge_wind_speed",
    metrics=metrics,
    description=(
        "Ridge Regression for Karachi 24-hour wind-speed forecasting. "
        "Outperformed the naive baseline on validation MAE, RMSE and R2."
    )
)

registered_model.save(str(MODEL_PATH))

print("\nModel registered successfully!")
print("Name:", registered_model.name)
print("Version:", registered_model.version)
print("Metrics:", metrics)
