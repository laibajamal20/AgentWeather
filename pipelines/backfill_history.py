from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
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

NUMERIC_FEATURES = [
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
    "wind_direction_cos",
]

TARGET_COLUMNS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "precipitation_probability_percent",
    "humidity_percent",
    "uv_index",
    "wind_speed_mps",
    "wind_direction_degrees",
]


def fetch_hourly_data(url, params, column_mapping):
    """Fetch hourly API data and convert it into a DataFrame."""
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    hourly = response.json()["hourly"]

    data = {"timestamp": hourly["time"]}
    for api_column, project_column in column_mapping.items():
        if api_column not in hourly:
            raise ValueError(f"Missing API field: {api_column}")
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
            "temperature_2m,relative_humidity_2m,precipitation,"
            "wind_speed_10m,wind_direction_10m,cloud_cover"
        ),
        "timezone": "GMT",
        "timeformat": "unixtime",
        "wind_speed_unit": "ms",
    }
    mapping = {
        "temperature_2m": "temperature_c",
        "relative_humidity_2m": "humidity_percent",
        "precipitation": "precipitation_mm",
        "wind_speed_10m": "wind_speed_mps",
        "wind_direction_10m": "wind_direction_degrees",
        "cloud_cover": "cloudiness_percent",
    }
    return fetch_hourly_data(WEATHER_URL, params, mapping)


def fetch_historical_forecast(start_date, end_date):
    """Fetch archived UV and rain-probability forecasts."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "uv_index,precipitation_probability",
        "timezone": "GMT",
        "timeformat": "unixtime",
    }
    mapping = {
        "uv_index": "uv_index",
        "precipitation_probability": "precipitation_probability_percent",
    }
    return fetch_hourly_data(HISTORICAL_FORECAST_URL, params, mapping)


def fetch_historical_air_quality():
    """Fetch the available historical AQI and pollutant data."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "us_aqi,pm2_5,pm10",
        "past_days": 92,
        "timezone": "GMT",
        "timeformat": "unixtime",
        "domains": "cams_global",
    }
    mapping = {
        "us_aqi": "aqi",
        "pm2_5": "pm25",
        "pm10": "pm10",
    }
    return fetch_hourly_data(AIR_QUALITY_URL, params, mapping)


def create_features_and_targets(data):
    """Create time features, rolling features and 24-hour targets."""
    data = data.sort_values("timestamp").copy()
    data["datetime"] = pd.to_datetime(data["timestamp"], unit="s", utc=True)

    # Preserve original values before imputation for target creation.
    raw_targets = data.copy()

    radians = np.deg2rad(
        pd.to_numeric(data["wind_direction_degrees"], errors="coerce")
    )
    data["wind_direction_sin"] = np.sin(radians)
    data["wind_direction_cos"] = np.cos(radians)

    data = data.set_index("datetime")

    # Impute short gaps only; keep longer gaps as NaN.
    for column in NUMERIC_FEATURES:
        series = pd.to_numeric(data[column], errors="coerce")
        series = series.interpolate(method="time", limit=3, limit_area="inside")
        data[column] = series.ffill(limit=2)

    # Cyclical calendar features.
    cyclic_periods = {
        "hour": (data.index.hour, 24),
        "day": (data.index.day_of_week, 7),
        "month": (data.index.month, 12),
    }
    for name, (values, period) in cyclic_periods.items():
        angle = 2 * np.pi * values / period
        data[f"{name}_sin"] = np.sin(angle)
        data[f"{name}_cos"] = np.cos(angle)

    # Rate of change and rolling averages.
    for column in NUMERIC_FEATURES:
        series = data[column]
        data[f"{column}_change"] = series.diff().fillna(0)
        data[f"{column}_rolling_3h"] = series.rolling(3, min_periods=1).mean()
        data[f"{column}_rolling_24h"] = series.rolling(24, min_periods=1).mean()

    data = data.reset_index(drop=False)

    # Shift un-imputed raw values forward/backward by TARGET_HOURS_AHEAD.
    for column in TARGET_COLUMNS:
        data[f"target_{column}"] = raw_targets[column].shift(
            -TARGET_HOURS_AHEAD
        )

    data["target_timestamp"] = data["timestamp"] + TARGET_HOURS_AHEAD * 3600

    # Drop rows missing any model feature or 24-hour target.
    excluded = set(TARGET_COLUMNS) | {"datetime", "target_timestamp"}
    feature_columns = [col for col in data.columns if col not in excluded]
    return data.dropna(subset=feature_columns)


def run_historical_backfill():
    """Build and save the historical training dataset."""
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    start = end - timedelta(days=HISTORY_DAYS - 1)
    start_date, end_date = start.isoformat(), end.isoformat()

    print(f"Backfilling {CITY}")
    print(f"Date range: {start_date} to {end_date}")

    sources = [
        fetch_historical_weather(start_date, end_date),
        fetch_historical_forecast(start_date, end_date),
        fetch_historical_air_quality(),
    ]

    full_times = pd.date_range(
        start=f"{start_date} 00:00:00",
        end=f"{end_date} 23:00:00",
        freq="h",
        tz="UTC",
    )
    merged = pd.DataFrame({
        "timestamp": (full_times.asi8 // 10**9).astype("int64")
    })
    for source in sources:
        merged = merged.merge(source, on="timestamp", how="left")

    merged.insert(0, "city", CITY)

    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "historical_merged_raw.csv"
    output_path = processed_dir / "historical_training_data.csv"

    merged.to_csv(raw_path, index=False)
    training_data = create_features_and_targets(merged)
    training_data.to_csv(output_path, index=False)

    print("\nHistorical backfill completed.")
    print(f"Raw records: {len(merged)}")
    print(f"Training records: {len(training_data)}")
    print(f"Training columns: {len(training_data.columns)}")
    print(f"Raw data saved: {raw_path}")
    print(f"Training data saved: {output_path}")


if __name__ == "__main__":
    run_historical_backfill()