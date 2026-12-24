
import pandas as pd

from config.hopsworks_client import get_feature_store
from agents.workflow import WeatherWorkflow


# Load data from Hopsworks
fs = get_feature_store()
fg = fs.get_feature_group(name="weather_features", version=1)

data = fg.read()
data["timestamp"] = pd.to_datetime(data["timestamp"])
data = data.sort_values("timestamp").reset_index(drop=True)

# Prepare input data
recent_data = data.tail(24).copy().reset_index(drop=True)
reference_data = data.iloc[:-24].copy()

# Build and run LangGraph workflow
workflow = WeatherWorkflow().build()

initial_state = {
    "recent_data": recent_data,
    "reference_data": reference_data
}

result = workflow.invoke(initial_state)

# Display results
print("\n========== 24-HOUR WEATHER REPORT ==========")
print(result["report"])

print("\n========== DRIFT DETECTION ==========")
print(result["drift_results"].to_string(index=False))
