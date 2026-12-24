
import pandas as pd
import numpy as np


class DriftAgent:

    def __init__(self):
        self.monitor_columns = [
            "aqi",
            "temperature_c",
            "humidity_percent",
            "precipitation_mm",
            "uv_index",
            "wind_speed_mps"
        ]

    def detect_drift(self, reference_data, current_data):

        drift_results = []

        for column in self.monitor_columns:

            if column not in reference_data.columns:
                continue

            if column not in current_data.columns:
                continue

            reference = reference_data[column].dropna()
            current = current_data[column].dropna()

            if len(reference) < 2 or len(current) < 2:
                continue

            reference_mean = reference.mean()
            current_mean = current.mean()
            reference_std = reference.std()

            if reference_std == 0 or pd.isna(reference_std):
                continue

            difference = abs(current_mean - reference_mean)
            standardized_difference = difference / reference_std

            status = (
                "Drift detected"
                if standardized_difference >= 2
                else "No significant drift"
            )

            drift_results.append({
                "feature": column,
                "reference_mean": round(reference_mean, 3),
                "current_mean": round(current_mean, 3),
                "standardized_difference": round(
                    standardized_difference, 3
                ),
                "status": status
            })

        return pd.DataFrame(drift_results)
