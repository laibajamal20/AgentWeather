
import requests

from config.settings import AQICN_API_TOKEN, CITY

url = f"https://api.waqi.info/feed/{CITY}/"

params = {
    "token": AQICN_API_TOKEN
}

response = requests.get(url, params=params, timeout=20)

print("Status Code:", response.status_code)

if response.status_code == 200:
    data = response.json()

    if data.get("status") == "ok":
        station = data["data"]

        print("\nAQICN API Connected Successfully!")
        print("City:", CITY)
        print("AQI:", station.get("aqi"))
        print("Station:", station.get("city", {}).get("name"))

        print("\nAvailable Pollutant Measurements:")

        iaqi = station.get("iaqi", {})

        for pollutant, value in iaqi.items():
            print(pollutant, ":", value.get("v"))

    else:
        print("AQICN API Error:", data.get("data"))

else:
    print("HTTP Error:", response.text)
