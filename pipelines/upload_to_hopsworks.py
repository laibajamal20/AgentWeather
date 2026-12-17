
from pathlib import Path

import pandas as pd

from config.hopsworks_client import get_feature_store


def load_datasets():
    """Load the two locally prepared datasets."""

    project_root = Path(__file__).resolve().parents[1]

    raw_path = project_root / "data" / "raw" / "historical_merged_raw.csv"
    training_path = (
        project_root / "data" / "processed" /
        "historical_training_data.csv"
    )

    raw_df = pd.read_csv(raw_path)
    training_df = pd.read_csv(training_path)

    # The timestamp column already identifies each observation.
    # Remove the redundant timezone-aware datetime column.
    training_df = training_df.drop(
        columns=["datetime"],
        errors="ignore"
    )

    return raw_df, training_df


def upload_feature_group(
    feature_store,
    dataframe,
    name,
    description
):
    """Create or retrieve a Feature Group and upload its data."""

    feature_group = feature_store.get_or_create_feature_group(
    name=name,
    version=1,
    description=description,
    primary_key=["city", "timestamp"],
    event_time="timestamp",
    online_enabled=False,
    time_travel_format="HUDI",
    stream=True
    )

    feature_group.insert(
        dataframe,
        wait=True
    )

    print(f"\nUploaded Feature Group: {name}")
    print(f"Records uploaded: {len(dataframe)}")

    return feature_group


def upload_historical_data():
    """Upload historical observations and engineered features."""

    raw_df, training_df = load_datasets()

    print("Connecting to Hopsworks...")
    feature_store = get_feature_store()

    print("\nUploading raw historical observations...")

    upload_feature_group(
        feature_store,
        raw_df,
        "weather_raw_observations",
        "Raw hourly weather and air-quality observations for Karachi."
    )

    print("\nUploading engineered weather features...")

    upload_feature_group(
        feature_store,
        training_df,
        "weather_features",
        "Engineered hourly weather features with 24-hour prediction targets."
    )

    print("\nHistorical data upload completed!")



def retry_training_features_upload():
    """Retry only the engineered weather features upload."""

    _, training_df = load_datasets()

    print("Connecting to Hopsworks...")
    feature_store = get_feature_store()

    print("Getting existing weather_features Feature Group...")

    feature_group = feature_store.get_feature_group(
        name="weather_features",
        version=1
    )

    print("Uploading engineered features...")

    feature_group.insert(
        training_df,
        wait=True
    )

    print("\nTraining features uploaded successfully!")
    print(f"Records: {len(training_df)}")


def verify_training_features():
    """Verify existing engineered features in Hopsworks."""

    print("Connecting to Hopsworks...")
    feature_store = get_feature_store()

    print("Retrieving existing weather_features Feature Group...")

    feature_group = feature_store.get_feature_group(
        name="weather_features",
        version=1
    )

    print("Reading materialized features from Hopsworks...")

    stored_df = feature_group.select(
    ["city", "timestamp"]
     ).read()   
      
    print("\n--- Feature Store Verification ---")
    print(f"Records stored: {len(stored_df)}")
    print(f"Number of features: {len(stored_df.columns)}")
    print(f"Columns: {list(stored_df.columns)}")
    print(f"Duplicate city/timestamp keys: "
          f"{stored_df.duplicated(['city', 'timestamp']).sum()}")
    print(f"Missing values: {stored_df.isnull().sum().sum()}")

    print("\nFirst five stored records:")
    print(stored_df.head())

    return stored_df

if __name__ == "__main__":
    verify_training_features()

