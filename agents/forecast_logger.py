
import pandas as pd

from config.hopsworks_client import get_feature_store
from config.settings import CITY


class ForecastLogger:

    def __init__(self):
        self.feature_store = get_feature_store()

        self.feature_group = (
            self.feature_store.get_or_create_feature_group(
                name="weather_forecast_ledger",
                version=1,
                description=(
                    "Ledger of generated 24-hour weather forecasts "
                    "for Karachi."
                ),
                primary_key=[
                    "city",
                    "forecast_created_at",
                    "target_timestamp",
                    "metric"
                ],
                event_time="forecast_created_at",
                online_enabled=False,
                time_travel_format="HUDI"
            )
        )

    def log_forecast(self, forecast, recent_data):

        latest_timestamp = pd.to_datetime(
            recent_data["timestamp"].iloc[-1],
            utc=True
        )

        created_at = pd.Timestamp.now(tz="UTC").tz_localize(None)

        city = (
            str(recent_data["city"].iloc[-1])
            if "city" in recent_data.columns
            else CITY
        )

        rows = []

        for i, row in forecast.reset_index(drop=True).iterrows():

            target_timestamp = (
                latest_timestamp + pd.Timedelta(hours=i + 1)
            ).tz_localize(None)

            for metric, value in row.items():

                rows.append({
                    "city": city,
                    "forecast_created_at": created_at,
                    "target_timestamp": target_timestamp,
                    "metric": metric,
                    "predicted_value": float(value)
                })

        ledger_df = pd.DataFrame(rows)

        self.feature_group.insert(
            ledger_df,
            wait=True
        )

        print(
            f"Forecast Ledger: saved {len(ledger_df)} records."
        )

        return ledger_df
