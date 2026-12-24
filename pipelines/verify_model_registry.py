
from config.hopsworks_client import connect_to_hopsworks


def verify_model_registry():
    print("Connecting to Hopsworks...")

    project = connect_to_hopsworks()

    print("Connected successfully!")

    print("\nAccessing Model Registry...")

    model_registry = project.get_model_registry()

    print("Model Registry connection successful!")

    print("\nAvailable registry methods:")

    for method in [
        "get_model",
        "get_models",
    ]:
        print(f"{method}: {hasattr(model_registry, method)}")

    return model_registry


if __name__ == "__main__":
    verify_model_registry()
