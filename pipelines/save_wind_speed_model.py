
import json
import joblib
import numpy as np

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from pipelines.train_models import (
    load_training_data,
    prepare_training_data,
    split_data
)


TARGET = "target_wind_speed_mps"
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

# 1. Load the same Hopsworks training data
print("Loading data from Hopsworks...")

df = load_training_data()
df, target_columns = prepare_training_data(df)

# 2. Reuse the existing chronological split
train_df, val_df, test_df = split_data(df)

# 3. Prepare features
feature_columns = [
    col for col in train_df.columns
    if col not in ["city", "timestamp"]
    and not col.startswith("target_")
]

X_train = train_df[feature_columns]
y_train = train_df[TARGET]

X_val = val_df[feature_columns]
y_val = val_df[TARGET]

# 4. Train Ridge using the same configuration
print("\nTraining Ridge wind-speed model...")

model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    Ridge(alpha=1.0)
)

model.fit(X_train, y_train)

# 5. Evaluate on validation data
predictions = model.predict(X_val)

ridge_metrics = {
    "MAE": float(mean_absolute_error(y_val, predictions)),
    "RMSE": float(np.sqrt(mean_squared_error(y_val, predictions))),
    "R2": float(r2_score(y_val, predictions))
}

# 6. Calculate naive baseline metrics
baseline_predictions = val_df["wind_speed_mps"]

baseline_metrics = {
    "MAE": float(mean_absolute_error(y_val, baseline_predictions)),
    "RMSE": float(np.sqrt(mean_squared_error(y_val, baseline_predictions))),
    "R2": float(r2_score(y_val, baseline_predictions))
}

# 7. Save model artifact
model_path = MODEL_DIR / "ridge_wind_speed.joblib"
joblib.dump(model, model_path)

# 8. Save metadata
metadata = {
    "model_name": "Ridge",
    "target": TARGET,
    "evaluation_split": "Validation",
    "feature_columns": feature_columns,
    "feature_count": len(feature_columns),
    "training_samples": len(train_df),
    "validation_samples": len(val_df),
    "ridge_validation_metrics": ridge_metrics,
    "naive_baseline_validation_metrics": baseline_metrics,
    "beats_baseline_by_mae": (
        ridge_metrics["MAE"] < baseline_metrics["MAE"]
    ),
    "model_artifact": str(model_path)
}

metadata_path = MODEL_DIR / "ridge_wind_speed_metadata.json"

with open(metadata_path, "w") as file:
    json.dump(metadata, file, indent=4)

# 9. Display results
print("\n--- Ridge Wind-Speed Validation Results ---")
print("Ridge:", ridge_metrics)
print("Naive Baseline:", baseline_metrics)

print("\nBeats baseline by MAE:", metadata["beats_baseline_by_mae"])
print("\nSaved model:", model_path)
print("Saved metadata:", metadata_path)
