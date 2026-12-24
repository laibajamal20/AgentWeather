
import pandas as pd

from config.hopsworks_client import get_feature_store
from agents.drift_agent import DriftAgent


# Load historical weather data
fs = get_feature_store()
fg = fs.get_feature_group(name="weather_features", version=1)

data = fg.read()
data["timestamp"] = pd.to_datetime(data["timestamp"])
data = data.sort_values("timestamp")

# Separate historical reference and recent observations
reference_data = data.iloc[:-24].copy()
current_data = data.tail(24).copy()

# Detect drift
agent = DriftAgent()
results = agent.detect_drift(reference_data, current_data)

print("\nWeather Data Drift Report:")
print(results.to_string(index=False))
