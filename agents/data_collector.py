
import requests
import pandas as pd
from datetime import datetime, timezone

from config.settings import LATITUDE, LONGITUDE, CITY



def collect_recent_hourly_data():
    """Collect recent hourly weather and air-quality data."""

    weather_url = "https://api.open-meteo.com/v1/forecast"

    weather_params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "precipitation_probability,"
            "uv_index,"
            "wind_speed_10m,"
            "wind_direction_10m,"
            "cloud_cover"
        ),
        "past_days": 2,
        "forecast_days": 1,
        "timezone": "GMT",
        "timeformat": "unixtime",
        "wind_speed_unit": "ms"
    }

    response = requests.get(
        weather_url, params=weather_params, timeout=30
    )
    response.raise_for_status()

    hourly = response.json()["hourly"]

    weather = pd.DataFrame({
        "timestamp": hourly["time"],
        "temperature_c": hourly["temperature_2m"],
        "humidity_percent": hourly["relative_humidity_2m"],
        "precipitation_mm": hourly["precipitation"],
        "precipitation_probability_percent":
            hourly["precipitation_probability"],
        "uv_index": hourly["uv_index"],
        "wind_speed_mps": hourly["wind_speed_10m"],
        "wind_direction_degrees": hourly["wind_direction_10m"],
        "cloudiness_percent": hourly["cloud_cover"]
    })

    air_url = "https://air-quality-api.open-meteo.com/v1/air-quality"

    air_params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "us_aqi,pm2_5,pm10",
        "past_days": 2,
        "forecast_days": 1,
        "timezone": "GMT",
        "timeformat": "unixtime",
        "domains": "cams_global"
    }

    response = requests.get(
        air_url, params=air_params, timeout=30
    )
    response.raise_for_status()

    air_hourly = response.json()["hourly"]

    air = pd.DataFrame({
        "timestamp": air_hourly["time"],
        "aqi": air_hourly["us_aqi"],
        "pm25": air_hourly["pm2_5"],
        "pm10": air_hourly["pm10"]
    })

    combined = weather.merge(
        air,
        on="timestamp",
        how="inner"
    )

    combined.insert(0, "city", CITY)

    combined = combined.sort_values("timestamp").reset_index(drop=True)

              # Keep historical/current observations only.
    current_hour = int(
     datetime.now(timezone.utc).replace(
        minute=0, second=0, microsecond=0
      ).timestamp()
    )

    combined = combined[
       combined["timestamp"] <= current_hour
    ].reset_index(drop=True)

    if combined.empty:
        raise ValueError("No matching weather and air-quality records.")

    return combined
