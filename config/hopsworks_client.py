
import hopsworks

from config.settings import (
    HOPSWORKS_API_KEY,
    HOPSWORKS_PROJECT_NAME,
    HOPSWORKS_HOST
)


def connect_to_hopsworks():
    """Connect to the AgentWeather Hopsworks project."""

    project = hopsworks.login(
        project=HOPSWORKS_PROJECT_NAME,
        host=HOPSWORKS_HOST,
        port=443,
        api_key_value=HOPSWORKS_API_KEY
    )

    return project


def get_feature_store():
    """Return the project's Feature Store."""

    project = connect_to_hopsworks()
    feature_store = project.get_feature_store()

    return feature_store
