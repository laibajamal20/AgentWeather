
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

import shutil
from pathlib import Path

from config.hopsworks_client import connect_to_hopsworks


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
REGISTRY_DIR = MODEL_DIR / "registry_download"

MODEL_NAME = "agentweather_multihorizon_lstm"
MODEL_VERSION = 1

ARTIFACTS = {
    "model": "agentweather_multihorizon.keras",
    "x_scaler": "multihorizon_x_scaler.pkl",
    "y_scaler": "multihorizon_y_scaler.pkl",
    "metadata": "multihorizon_model_metadata.json"
}


class ForecastAgent:

    def __init__(self):

        paths = None

        try:
            print("Loading model from Hopsworks Model Registry...")

            project = connect_to_hopsworks()
            mr = project.get_model_registry()

            registered_model = mr.get_model(
                name=MODEL_NAME,
                version=MODEL_VERSION
            )

            if REGISTRY_DIR.exists():
             shutil.rmtree(REGISTRY_DIR)

            REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
            downloaded_path = registered_model.download(
                local_path=str(REGISTRY_DIR)
            )

            artifact_dir = Path(downloaded_path)

            registry_paths = {}

            for key, filename in ARTIFACTS.items():

                matches = list(artifact_dir.rglob(filename))

                if not matches:
                    raise FileNotFoundError(
                        f"Registry artifact missing: {filename}"
                    )

                registry_paths[key] = matches[0]

            paths = registry_paths

            print("Hopsworks model and artifacts loaded successfully.")

        except Exception as error:

            print("Registry loading failed:", error)
            print("Checking local model files...")

            local_paths = {
                key: MODEL_DIR / filename
                for key, filename in ARTIFACTS.items()
            }

            missing = [
                str(path)
                for path in local_paths.values()
                if not path.exists()
            ]

            if missing:
                raise FileNotFoundError(
                    f"Local fallback artifacts missing: {missing}"
                )

            paths = local_paths

            print("Using local model files.")

        self.model = tf.keras.models.load_model(paths["model"])

        self.x_scaler = joblib.load(paths["x_scaler"])
        self.y_scaler = joblib.load(paths["y_scaler"])

        with open(paths["metadata"], "r") as file:
            self.metadata = json.load(file)

        self.feature_columns = self.metadata["feature_columns"]

        print("ForecastAgent initialized successfully.")

    def predict(self, recent_data):

        if len(recent_data) != 24:
            raise ValueError(
                "Forecast requires exactly 24 hourly observations."
            )

        data = recent_data[self.feature_columns].copy()

        if data.isnull().any().any():
            raise ValueError("Input data contains missing values.")

        values = data.to_numpy(dtype=float)

        scaled = self.x_scaler.transform(values)

        X = scaled.reshape(
            1, 24, len(self.feature_columns)
        )

        predictions = self.model.predict(X, verbose=0)

        predictions = self.y_scaler.inverse_transform(
            predictions.reshape(-1, predictions.shape[-1])
        )

        predictions = predictions.reshape(24, -1)

        # Precipitation probability: fraction to percentage
        predictions[:, 3] *= 100

        # Physical limits
        predictions[:, 0] = np.clip(predictions[:, 0], 0, None)
        predictions[:, 2] = np.clip(predictions[:, 2], 0, None)
        predictions[:, 3] = np.clip(predictions[:, 3], 0, 100)
        predictions[:, 4] = np.clip(predictions[:, 4], 0, 100)
        predictions[:, 5] = np.clip(predictions[:, 5], 0, 11)
        predictions[:, 6] = np.clip(predictions[:, 6], 0, None)

        # Wind direction: sine/cosine to degrees
        sin_values = predictions[:, 7].copy()
        cos_values = predictions[:, 8].copy()

        predictions[:, 7] = (
            np.degrees(np.arctan2(sin_values, cos_values)) + 360
        ) % 360

        predictions = predictions[:, :8]

        return pd.DataFrame(
            predictions,
            columns=[
                "aqi",
                "temperature_c",
                "precipitation_mm",
                "precipitation_probability_percent",
                "humidity_percent",
                "uv_index",
                "wind_speed_mps",
                "wind_direction_degrees"
            ]
        )
