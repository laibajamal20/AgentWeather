
from pathlib import Path

from config.hopsworks_client import connect_to_hopsworks


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "registry_artifacts"

def register_model():
    print("Connecting to Hopsworks...")
    project = connect_to_hopsworks()
    mr = project.get_model_registry()

    print("Creating model registration...")

    model = mr.python.create_model(
        name="agentweather_multihorizon_lstm",
        version=1,
        description=(
            "Experimental encoder-decoder LSTM forecasting "
            "24 hourly weather observations for Karachi. "
            "Uses 24 hours of historical input and 55 features "
            "to predict 8 weather variables."
        ),
        metrics={
            "AQI_MAE": 13.4455,
            "AQI_RMSE": 16.2801,
            "Temperature_MAE": 4.2842,
            "Temperature_RMSE": 4.6853,
            "Humidity_MAE": 16.0872,
            "Humidity_RMSE": 20.8836,
            "UV_MAE": 0.5443,
            "UV_RMSE": 0.8414,
            "Wind_Speed_MAE": 0.5997,
            "Wind_Speed_RMSE": 0.7735,
        },
    )

    print("Uploading model and supporting artifacts...")
    registered_model = model.save(model_path=str(MODEL_DIR))

    print("\nModel registration completed!")
    print("Name:", registered_model.name)
    print("Version:", registered_model.version)


if __name__ == "__main__":
    register_model()
