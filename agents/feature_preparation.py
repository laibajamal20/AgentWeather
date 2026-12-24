
import numpy as np
import pandas as pd

from pipelines.backfill_history import NUMERIC_FEATURES


def prepare_latest_features(dataframe):
    """
    Convert recent hourly observations into the exact
    feature format expected by the registered Ridge model.
    """

    data = dataframe.copy()

    data = data.sort_values("timestamp")
    data["datetime"] = pd.to_datetime(
        data["timestamp"], unit="s", utc=True
    )

    # Convert wind direction into cyclical features.
    radians = np.deg2rad(
        pd.to_numeric(
            data["wind_direction_degrees"],
            errors="coerce"
        )
    )

    data["wind_direction_sin"] = np.sin(radians)
    data["wind_direction_cos"] = np.cos(radians)

    data = data.set_index("datetime")

    # Apply the same short-gap imputation as historical training.
    for column in NUMERIC_FEATURES:
        series = pd.to_numeric(data[column], errors="coerce")
        series = series.interpolate(
            method="time",
            limit=3,
            limit_area="inside"
        )
        data[column] = series.ffill(limit=2)

    # Calendar features.
    cyclic_periods = {
        "hour": (data.index.hour, 24),
        "day": (data.index.day_of_week, 7),
        "month": (data.index.month, 12),
    }

    for name, (values, period) in cyclic_periods.items():
        angle = 2 * np.pi * values / period
        data[f"{name}_sin"] = np.sin(angle)
        data[f"{name}_cos"] = np.cos(angle)

    # Change and rolling features.
    for column in NUMERIC_FEATURES:
        series = data[column]

        data[f"{column}_change"] = series.diff().fillna(0)
        data[f"{column}_rolling_3h"] = (
            series.rolling(3, min_periods=1).mean()
        )
        data[f"{column}_rolling_24h"] = (
            series.rolling(24, min_periods=1).mean()
        )

    data = data.reset_index()

    # The model requires all features, with no missing values.
    if data.empty:
        raise ValueError("No weather records available.")

    latest = data.iloc[-1]

    return latest
