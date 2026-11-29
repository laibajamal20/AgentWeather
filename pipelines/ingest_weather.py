
import requests

from config.settings import (
    OPENWEATHER_API_KEY,
    CITY,
    LATITUDE,
    LONGITUDE
)

from config.settings import AQICN_API_TOKEN

from datetime import datetime, timezone

import pandas as pd

def fetch_current_weather():
    """
    Fetch the current weather observations for Karachi
    from the OpenWeather API.
    """

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "lat": LATITUDE,
        "lon": LONGITUDE,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric"
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()

    weather_record = {
        "city": CITY,
        "timestamp": data["dt"],
        "temperature_c": data["main"].get("temp"),
        "humidity_percent": data["main"].get("humidity"),
        "weather_description": data["weather"][0].get("description"),
        "wind_speed_mps": data.get("wind", {}).get("speed"),
        "wind_direction_degrees": data.get("wind", {}).get("deg"),
    }

    return weather_record



def fetch_weather_forecast():
    """
    Fetch the 5-day weather forecast for Karachi
    at 3-hour intervals.
    """

    url = "https://api.openweathermap.org/data/2.5/forecast"

    params = {
        "lat": LATITUDE,
        "lon": LONGITUDE,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric"
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()

    # Fetch hourly UV Index forecasts
    uv_data = fetch_uv_forecast()

    forecast_records = []

    for item in data["list"]:
        forecast_record = {
            "city": CITY,
            "timestamp": item["dt"],
            "temperature_c": item["main"].get("temp"),
            "humidity_percent": item["main"].get("humidity"),
            "weather_description": item["weather"][0].get("description"),
            "wind_speed_mps": item.get("wind", {}).get("speed"),
            "wind_direction_degrees": item.get("wind", {}).get("deg"),
            "precipitation_mm": item.get("rain", {}).get("3h", 0),

            "precipitation_probability_percent": (
              item.get("pop", 0) * 100
            ),

           "cloudiness_percent": item.get("clouds", {}).get("all"),
           "uv_index": uv_data.get(item["dt"]),
        }

        forecast_records.append(forecast_record)

    return forecast_records

def fetch_uv_forecast():
    """
    Fetch hourly UV Index forecasts for Karachi
    using the Open-Meteo API.
    """

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "uv_index",
        "forecast_days": 7,
        "timezone": "GMT",
        "timeformat": "unixtime"
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()

    hourly_data = data["hourly"]

    uv_records = {}

    for timestamp, uv_index in zip(
        hourly_data["time"],
        hourly_data["uv_index"]
    ):
        uv_records[timestamp] = uv_index

    return uv_records


def fetch_hourly_weather_forecast():
    """
    Fetch hourly weather forecasts for Karachi
    using Open-Meteo.
    """

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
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
        "forecast_days": 7,
        "timezone": "GMT",
        "timeformat": "unixtime",
        "wind_speed_unit": "ms"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    hourly_data = data["hourly"]

    records = []

    for i, timestamp in enumerate(hourly_data["time"]):

        record = {
            "city": CITY,
            "timestamp": timestamp,

            "temperature_c": hourly_data["temperature_2m"][i],
            "humidity_percent": hourly_data["relative_humidity_2m"][i],

            "precipitation_mm": hourly_data["precipitation"][i],
            "precipitation_probability_percent": (
                hourly_data["precipitation_probability"][i]
            ),

            "uv_index": hourly_data["uv_index"][i],

            "wind_speed_mps": hourly_data["wind_speed_10m"][i],
            "wind_direction_degrees": (
                hourly_data["wind_direction_10m"][i]
            ),

            "cloudiness_percent": hourly_data["cloud_cover"][i],

            "weather_source": "Open-Meteo"
        }

        records.append(record)

    return records



def fetch_air_quality():
    """
    Fetch current air-quality data for Karachi
    using the AQICN API.
    """

    url = "https://api.waqi.info/feed/@-401143/"
    params = {
        "token": AQICN_API_TOKEN
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()

    if data.get("status") != "ok":
        raise ValueError(f"AQICN API error: {data.get('data')}")

    station = data["data"]

    timestamp = station.get("time", {}).get("v")

    if not timestamp or not is_air_quality_fresh(timestamp):
      raise ValueError(
        "AQICN data is missing a timestamp or is outdated!"
    )

    air_quality_record = {
        "city": CITY,
        "timestamp": station.get("time", {}).get("v"),
        "aqi": station.get("aqi"),
        "station": station.get("city", {}).get("name"),
        "individual_index_readings": station.get("iaqi", {}),
    }

    return air_quality_record


def collect_current_conditions():
    """
    Collect current weather and air-quality data
    and combine them into one structured record.
    """

    weather_data = fetch_current_weather()
    air_quality_data = fetch_air_quality()

    combined_record = {
        "city": CITY,

        # Weather observations
        "weather_timestamp": weather_data["timestamp"],
        "temperature_c": weather_data["temperature_c"],
        "humidity_percent": weather_data["humidity_percent"],
        "weather_description": weather_data["weather_description"],
        "wind_speed_mps": weather_data["wind_speed_mps"],
        "wind_direction_degrees": weather_data["wind_direction_degrees"],

        # Air-quality observations
        "aqi_timestamp": air_quality_data["timestamp"],
        "aqi": air_quality_data["aqi"],
        "aqi_station": air_quality_data["station"],
        # Individual air-quality index readings
        "pm1_index": air_quality_data["individual_index_readings"].get(
        "pm1", {}
         ).get("v"),

        "pm25_index": air_quality_data["individual_index_readings"].get(
        "pm25", {}
        ).get("v"),

        "pm10_index": air_quality_data["individual_index_readings"].get(
        "pm10", {}
        ).get("v"),
    }

    return combined_record


def is_air_quality_fresh(timestamp, max_age_hours=2):
    """
    Check whether an AQICN observation is recent.
    """

    observation_time = datetime.fromtimestamp(
        timestamp, timezone.utc
    )

    current_time = datetime.now(timezone.utc)

    age = current_time - observation_time

    return age.total_seconds() <= max_age_hours * 3600


def collect_weather_dataframe():
    """
    Collect current weather and AQI data
    and convert the combined record into a DataFrame.
    """

    combined_record = collect_current_conditions()

    df = pd.DataFrame([combined_record])

    return df
