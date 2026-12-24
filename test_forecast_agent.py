
import pandas as pd

from config.hopsworks_client import get_feature_store
from agents.forecast_agent import ForecastAgent

# Load latest 24 hourly observations from Hopsworks
fs = get_feature_store()

fg = fs.get_feature_group(
    name="weather_features",
    version=1
)

data = fg.read()

data["timestamp"] = pd.to_datetime(data["timestamp"])
data = data.sort_values("timestamp")

recent_data = data.tail(24).reset_index(drop=True)

# Run Forecast Agent
agent = ForecastAgent()
forecast = agent.predict(recent_data)

print("\n24-Hour Weather Forecast:")
print(forecast.to_string(index=False))
print("\nForecast rows:", len(forecast))
