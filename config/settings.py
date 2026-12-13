
import os
from pathlib import Path
from dotenv import load_dotenv

# Main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# API credentials
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
AQICN_API_TOKEN = os.getenv("AQICN_API_TOKEN")

# Project location
CITY = "Karachi"
COUNTRY = "Pakistan"

# Karachi geographical coordinates
LATITUDE = 24.8607
LONGITUDE = 67.0011

# Local timezone
TIMEZONE = "Asia/Karachi"

# Validate API credentials
if not OPENWEATHER_API_KEY:
    raise ValueError("OpenWeather API key is missing!")

if not AQICN_API_TOKEN:
    raise ValueError("AQICN API token is missing!")

HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME")
HOPSWORKS_HOST = os.getenv("HOPSWORKS_HOST")