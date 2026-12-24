
from agents.alert_agent import AlertAgent
from agents.forecast_agent import ForecastAgent
from config.hopsworks_client import get_feature_store

import pandas as pd

fs = get_feature_store()
fg = fs.get_feature_group(name="weather_features", version=1)

data = fg.read()
data["timestamp"] = pd.to_datetime(data["timestamp"])
data = data.sort_values("timestamp")

forecast_agent = ForecastAgent()
forecast = forecast_agent.predict(data.tail(24).reset_index(drop=True))

alert_agent = AlertAgent()
alerts = alert_agent.generate_alerts(forecast)

print("\nWeather Alerts:")
for alert in alerts:
    print("-", alert)
