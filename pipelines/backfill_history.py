
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from config.settings import CITY, LATITUDE, LONGITUDE


WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_FORECAST_URL = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast"
)
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

HISTORY_DAYS = 90
TARGET_HOURS_AHEAD = 24


def fetch_hourly_data(url, params, column_mapping):
    """Fetch hourly API data and convert it into a DataFrame."""

    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()

    hourly = response.json()["hourly"]

    data = {
        "timestamp": hourly["time"]
    }

    for api_column, project_column in column_mapping.items():
        if api_column not in hourly:
            raise ValueError(
                f"Missing API field: {api_column}"
            )

        data[project_column] = hourly[api_column]

    return pd.DataFrame(data)


def fetch_historical_weather(start_date, end_date):
    """Fetch historical weather observations."""

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "wind_speed_10m,"
            "wind_direction_10m,"
            "cloud_cover"
        ),
        "timezone": "GMT",
        "timeformat": "unixtime",
        "wind_speed_unit": "ms"
    }

    mapping = {
        "temperature_2m": "temperature_c",
        "relative_humidity_2m": "humidity_percent",
        "precipitation": "precipitation_mm",
        "wind_speed_10m": "wind_speed_mps",
        "wind_direction_10m": "wind_direction_degrees",
        "cloud_cover": "cloudiness_percent"
    }

    return fetch_hourly_data(WEATHER_URL, params, mapping)


def fetch_historical_forecast(start_date, end_date):
    """Fetch archived UV and rain-probability forecasts."""

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": (
            "uv_index,"
            "precipitation_probability"
        ),
        "timezone": "GMT",
        "timeformat": "unixtime"
    }

    mapping = {
        "uv_index": "uv_index",
        "precipitation_probability": (
            "precipitation_probability_percent"
        )
    }

    return fetch_hourly_data(
        HISTORICAL_FORECAST_URL, params, mapping
    )


def fetch_historical_air_quality():
    """Fetch the available historical AQI and pollutant data."""

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "us_aqi,pm2_5,pm10",
        "past_days": 92,
        "timezone": "GMT",
        "timeformat": "unixtime",
        "domains": "cams_global"
    }

    mapping = {
        "us_aqi": "aqi",
        "pm2_5": "pm25",
        "pm10": "pm10"
    }

    return fetch_hourly_data(
        AIR_QUALITY_URL, params, mapping
    )


def create_features_and_targets(data):
    """Create time features, rolling features and 24-hour targets."""

    data = data.sort_values("timestamp").copy()

    data["datetime"] = pd.to_datetime(
        data["timestamp"], unit="s", utc=True
    )

    # Preserve original values for target creation.
    raw_targets = data.copy()

    # Convert wind direction into cyclic features.
    radians = pd.to_numeric(
        data["wind_direction_degrees"], errors="coerce"
    ) * 3.141592653589793 / 180

    data["wind_direction_sin"] = __import__("numpy").sin(radians)
    data["wind_direction_cos"] = __import__("numpy").cos(radians)

    numeric_features = [
        "aqi",
        "temperature_c",
        "humidity_percent",
        "precipitation_mm",
        "precipitation_probability_percent",
        "uv_index",
        "wind_speed_mps",
        "pm25",
        "pm10",
        "cloudiness_percent",
        "wind_direction_sin",
        "wind_direction_cos"
    ]

    # Impute short gaps only. Longer gaps remain missing.
    data = data.set_index("datetime")

    for column in numeric_features:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )
        data[column] = data[column].interpolate(
            method="time",
            limit=3,
            limit_area="inside"
        )
        data[column] = data[column].ffill(limit=2)

    # Time-based features.
    hour = data.index.hour
    day = data.index.day_of_week
    month = data.index.month

    import numpy as np

    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["day_sin"] = np.sin(2 * np.pi * day / 7)
    data["day_cos"] = np.cos(2 * np.pi * day / 7)
    data["month_sin"] = np.sin(2 * np.pi * month / 12)
    data["month_cos"] = np.cos(2 * np.pi * month / 12)

    # Rate of change and rolling averages.
    for column in numeric_features:
        data[f"{column}_change"] = data[column].diff().fillna(0)
        data[f"{column}_rolling_3h"] = (
            data[column].rolling(3, min_periods=1).mean()
        )
        data[f"{column}_rolling_24h"] = (
            data[column].rolling(24, min_periods=1).mean()
        )

    data = data.reset_index()

    # Create targets from original, non-imputed values.
    target_columns = [
        "aqi",
        "temperature_c",
        "precipitation_mm",
        "precipitation_probability_percent",
        "humidity_percent",
        "uv_index",
        "wind_speed_mps",
        "wind_direction_degrees"
    ]

    targets = pd.DataFrame({
        f"target_{column}": raw_targets[column].shift(
            -TARGET_HOURS_AHEAD
        )
        for column in target_columns
    })

    data = pd.concat(
        [data.reset_index(drop=True), targets],
        axis=1
    )

    data["target_timestamp"] = (
        data["timestamp"] + TARGET_HOURS_AHEAD * 3600
    )

    # Never invent target values. Remove rows without all targets
    # or with unresolved feature gaps.
    feature_columns = [
        column for column in data.columns
        if column not in target_columns
        and not column.startswith("target_")
        and column not in ["datetime", "target_timestamp"]
    ]

    data = data.dropna(
        subset=feature_columns + [
            f"target_{column}" for column in target_columns
        ]
    )

    return data


def run_historical_backfill():
    """Build and save the historical training dataset."""

    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    start = end - timedelta(days=HISTORY_DAYS - 1)

    start_date = start.isoformat()
    end_date = end.isoformat()

    print(f"Backfilling {CITY}")
    print(f"Date range: {start_date} to {end_date}")

    weather = fetch_historical_weather(
        start_date, end_date
    )

    archived_forecast = fetch_historical_forecast(
        start_date, end_date
    )

    air_quality = fetch_historical_air_quality()

    # Keep a complete hourly UTC timeline.
    full_times = pd.date_range(
        start=f"{start_date} 00:00:00",
        end=f"{end_date} 23:00:00",
        freq="h",
        tz="UTC"
    )

    timeline = pd.DataFrame({
    "timestamp": [
        int(timestamp.timestamp())
        for timestamp in full_times
    ]
    })

    merged = timeline.merge(
        weather, on="timestamp", how="left"
    )

    merged = merged.merge(
        archived_forecast, on="timestamp", how="left"
    )

    merged = merged.merge(
        air_quality, on="timestamp", how="left"
    )

    merged.insert(0, "city", CITY)

    # Save the un-imputed merged source data for traceability.
    project_root = Path(__file__).resolve().parents[1]

    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "historical_merged_raw.csv"
    merged.to_csv(raw_path, index=False)

    training_data = create_features_and_targets(merged)

    output_path = (
        processed_dir / "historical_training_data.csv"
    )

    training_data.to_csv(output_path, index=False)

    print("\nHistorical backfill completed.")
    print(f"Raw records: {len(merged)}")
    print(f"Training records: {len(training_data)}")
    print(f"Training columns: {len(training_data.columns)}")
    print(f"Raw data saved: {raw_path}")
    print(f"Training data saved: {output_path}")


if __name__ == "__main__":
    run_historical_backfill()
