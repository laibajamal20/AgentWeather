import shutil
from pathlib import Path

import joblib

from config.hopsworks_client import connect_to_hopsworks


BASE_DIR = Path(__file__).resolve().parent.parent
REGISTRY_DIR = BASE_DIR / "models" / "champion_models"


def load_registered_sklearn_model(name, version, artifact_name):
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

    download_dir = REGISTRY_DIR / name

    if download_dir.exists():
        shutil.rmtree(download_dir)

    download_dir.mkdir(parents=True, exist_ok=True)

    project = connect_to_hopsworks()
    registry = project.get_model_registry()

    registered_model = registry.get_model(
        name=name,
        version=version
    )

    downloaded_path = registered_model.download(
        local_path=str(download_dir)
    )

    artifact_dir = Path(downloaded_path)

    matches = list(artifact_dir.rglob(artifact_name))

    if not matches:
        raise FileNotFoundError(
            f"Could not find {artifact_name} in {artifact_dir}"
        )

    model = joblib.load(matches[0])

    print(f"Loaded registered model: {name}, version {version}")

    return model