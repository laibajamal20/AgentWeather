from config.hopsworks_client import connect_to_hopsworks

print("Connecting to Hopsworks...")
project = connect_to_hopsworks()

mr = project.get_model_registry()

model_name = "agentweather_ridge_wind_speed"

print(f"\nChecking model: {model_name}")

models = mr.get_models(name=model_name)

for model in models:
    print(f"Name: {model.name}")
    print(f"Version: {model.version}")
    print("-" * 40)