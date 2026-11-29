
import requests

from config.settings import (
    OPENWEATHER_API_KEY,
    CITY,
    LATITUDE,
    LONGITUDE
)

url = "https://api.openweathermap.org/data/2.5/weather"

params = {
    "lat": LATITUDE,
    "lon": LONGITUDE,
    "appid": OPENWEATHER_API_KEY,
    "units": "metric"
}

response = requests.get(url, params=params, timeout=20)

print("Status Code:", response.status_code)

if response.status_code == 200:
    data = response.json()

    print("\nOpenWeather API Connected Successfully!")
    print("City:", CITY)
    print("Temperature:", data["main"]["temp"], "°C")
    print("Humidity:", data["main"]["humidity"], "%")
    print("Weather:", data["weather"][0]["description"])
    print("Wind Speed:", data["wind"]["speed"], "m/s")
    print("Wind Direction:", data["wind"].get("deg", "Unavailable"))

else:
    print("API request failed:")
    print(response.text)
