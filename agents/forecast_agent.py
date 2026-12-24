
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "agentweather_multihorizon.keras"
X_SCALER_PATH = MODEL_DIR / "multihorizon_x_scaler.pkl"
Y_SCALER_PATH = MODEL_DIR / "multihorizon_y_scaler.pkl"
METADATA_PATH = MODEL_DIR / "multihorizon_model_metadata.json"


class ForecastAgent:

    def __init__(self):
        self.model = tf.keras.models.load_model(MODEL_PATH)
        self.x_scaler = joblib.load(X_SCALER_PATH)
        self.y_scaler = joblib.load(Y_SCALER_PATH)

        with open(METADATA_PATH, "r") as file:
            self.metadata = json.load(file)

        self.feature_columns = self.metadata["feature_columns"]

    def predict(self, recent_data):

        if len(recent_data) != 24:
            raise ValueError("Forecast requires exactly 24 hourly observations.")

        data = recent_data[self.feature_columns].copy()

        if data.isnull().any().any():
            raise ValueError("Input data contains missing values.")

        values = data.to_numpy(dtype=float)

        scaled = self.x_scaler.transform(values)
        X = scaled.reshape(1, 24, len(self.feature_columns))

        predictions = self.model.predict(X, verbose=0)

        predictions = self.y_scaler.inverse_transform(
            predictions.reshape(-1, predictions.shape[-1])
        )

        predictions = predictions.reshape(24, -1)

        # Apply physical limits
        predictions[:, 0] = np.clip(predictions[:, 0], 0, None)
        predictions[:, 2] = np.clip(predictions[:, 2], 0, None)
        predictions[:, 3] = np.clip(predictions[:, 3], 0, 100)
        predictions[:, 4] = np.clip(predictions[:, 4], 0, 100)
        predictions[:, 5] = np.clip(predictions[:, 5], 0, 11)
        predictions[:, 6] = np.clip(predictions[:, 6], 0, None)

        # Convert wind direction to degrees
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
