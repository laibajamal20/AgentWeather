
import pandas as pd

from config.hopsworks_client import get_feature_store
from agents.forecast_agent import ForecastAgent
from agents.alert_agent import AlertAgent
from agents.report_agent import ReportAgent


# Load latest 24 observations
fs = get_feature_store()
fg = fs.get_feature_group(name="weather_features", version=1)

data = fg.read()
data["timestamp"] = pd.to_datetime(data["timestamp"])
data = data.sort_values("timestamp")

recent_data = data.tail(24).reset_index(drop=True)

# Generate forecast
forecast_agent = ForecastAgent()
forecast = forecast_agent.predict(recent_data)

# Generate alerts
alert_agent = AlertAgent()
alerts = alert_agent.generate_alerts(forecast)

# Generate weather report
report_agent = ReportAgent()
report = report_agent.generate_report(forecast, alerts)

print(report)
