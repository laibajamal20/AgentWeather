import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from config.hopsworks_client import connect_to_hopsworks
from agents.model_loader import load_registered_sklearn_model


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

OUTPUT_COLUMNS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "precipitation_probability_percent",
    "humidity_percent",
    "uv_index",
    "wind_speed_mps",
    "wind_direction_degrees"
]


class ForecastAgent:

    def __init__(self):

        print("Loading LSTM from Hopsworks Registry...")

        try:
            project = connect_to_hopsworks()
            registry = project.get_model_registry()

            registered_model = registry.get_model(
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

            paths = {}

            for key, filename in ARTIFACTS.items():
                matches = list(artifact_dir.rglob(filename))

                if not matches:
                    raise FileNotFoundError(
                        f"Missing registry artifact: {filename}"
                    )

                paths[key] = matches[0]

            print("LSTM Registry artifacts downloaded.")

        except Exception as error:
            print("LSTM Registry loading failed:", error)
            print("Trying local LSTM artifacts...")

            paths = {
                key: MODEL_DIR / filename
                for key, filename in ARTIFACTS.items()
            }

            missing = [
                str(path)
                for path in paths.values()
                if not path.exists()
            ]

            if missing:
                raise FileNotFoundError(
                    f"Missing local LSTM artifacts: {missing}"
                )

        self.model = tf.keras.models.load_model(paths["model"])
        self.x_scaler = joblib.load(paths["x_scaler"])
        self.y_scaler = joblib.load(paths["y_scaler"])

        with open(paths["metadata"], "r") as file:
            self.metadata = json.load(file)

        self.feature_columns = self.metadata["feature_columns"]

        print("Loading selected classical champions...")

        self.humidity_model = load_registered_sklearn_model(
            name="agentweather_ridge_humidity",
            version=1,
            artifact_name="humidity_percent.joblib"
        )

        self.precipitation_probability_model = (
            load_registered_sklearn_model(
                name="agentweather_random_forest_precipitation_probability",
                version=1,
                artifact_name="precipitation_probability_percent.joblib"
            )
        )

        print("All champion models loaded successfully.")

    def predict(self, recent_data):

        if len(recent_data) != 24:
            raise ValueError(
                "Forecast requires exactly 24 hourly observations."
            )

        missing = [
            col for col in self.feature_columns
            if col not in recent_data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing forecast features: {missing}"
            )

        data = recent_data[self.feature_columns].copy()

        if data.isnull().any().any():
            raise ValueError(
                "Input data contains missing values."
            )

        # --------------------------------
        # 1. LSTM: 24-hour forecast sequence
        # --------------------------------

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

        # Convert precipitation probability to percentage.
        predictions[:, 3] *= 100

        # Convert wind direction sine/cosine to degrees.
        sin_values = predictions[:, 7].copy()
        cos_values = predictions[:, 8].copy()

        wind_direction = (
            np.degrees(
                np.arctan2(sin_values, cos_values)
            ) + 360
        ) % 360

        result = pd.DataFrame({
            "aqi": predictions[:, 0],
            "temperature_c": predictions[:, 1],
            "precipitation_mm": predictions[:, 2],
            "precipitation_probability_percent": predictions[:, 3],
            "humidity_percent": predictions[:, 4],
            "uv_index": predictions[:, 5],
            "wind_speed_mps": predictions[:, 6],
            "wind_direction_degrees": wind_direction
        })
        result = result.astype("float64")

        # --------------------------------
        # 2. Naive persistence champions
        # --------------------------------

        latest = recent_data.iloc[-1]

        baseline_metrics = [
            "aqi",
            "temperature_c",
            "uv_index",
            "wind_direction_degrees"
        ]

        for metric in baseline_metrics:
            result[metric] = float(latest[metric])

        # --------------------------------
        # 3. Ridge: humidity endpoint
        # --------------------------------

        latest_features = data.iloc[[-1]]

        humidity_prediction = self.humidity_model.predict(
            latest_features
        )[0]

        result.loc[
            result.index[-1], "humidity_percent"
        ] = humidity_prediction

        # --------------------------------
        # 4. Random Forest: rain probability endpoint
        # --------------------------------

        rain_probability = (
            self.precipitation_probability_model.predict(
                latest_features
            )[0]
        )

        result.loc[
            result.index[-1],
            "precipitation_probability_percent"
        ] = rain_probability

        # --------------------------------
        # 5. Physical limits
        # --------------------------------

        result["aqi"] = result["aqi"].clip(lower=0)
        result["precipitation_mm"] = (
            result["precipitation_mm"].clip(lower=0)
        )

        result["precipitation_probability_percent"] = (
            result["precipitation_probability_percent"]
            .clip(0, 100)
        )

        result["humidity_percent"] = (
            result["humidity_percent"].clip(0, 100)
        )

        result["uv_index"] = result["uv_index"].clip(0, 11)
        result["wind_speed_mps"] = (
            result["wind_speed_mps"].clip(lower=0)
        )

        result["wind_direction_degrees"] = (
            result["wind_direction_degrees"] % 360
        )

        return result[OUTPUT_COLUMNS]