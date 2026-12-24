
from pathlib import Path
import joblib

from config.hopsworks_client import connect_to_hopsworks


def load_registered_wind_model():
    """Download and load the registered Ridge model."""

    project = connect_to_hopsworks()
    registry = project.get_model_registry()

    registered_model = registry.get_model(
        "agentweather_ridge_wind_speed",
        version=1
    )

    model_folder = Path(registered_model.download())

    model_path = model_folder / "ridge_wind_speed.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Registered model artifact not found: {model_path}"
        )

    model = joblib.load(model_path)

    return model, registered_model
