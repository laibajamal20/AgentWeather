
import uuid
import pandas as pd

from config.hopsworks_client import get_feature_store


class DriftLogger:

    def __init__(self):
        fs = get_feature_store()

        self.feature_group = fs.get_or_create_feature_group(
            name="drift_event_logs",
            version=1,
            description="Weather feature drift detection events and actions.",
            primary_key=["event_id"],
            event_time="timestamp",
            online_enabled=False,
            time_travel_format="HUDI"
        )

    def log_drift(self, results):

        if results.empty:
            print("Drift Log: No metrics available to log.")
            return

        rows = []

        for _, row in results.iterrows():
            detected = row["status"] == "Drift detected"

            rows.append({
                "event_id": str(uuid.uuid4()),
                "timestamp": pd.Timestamp.now(tz="UTC").tz_localize(None),
                "metric": row["feature"],
                "drift_type": "standardized_mean_shift",
                "score": float(row["standardized_difference"]),
                "threshold": 2.0,
                "status": row["status"],
                "action": (
                    "Investigate data and monitor"
                    if detected
                    else "No action required"
                )
            })

        self.feature_group.insert(pd.DataFrame(rows), wait=True)

        print(f"Drift Log: saved {len(rows)} records.")
