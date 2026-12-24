
class AlertAgent:

    def generate_alerts(self, forecast):

        alerts = []

        for index, row in forecast.iterrows():
            hour = index + 1

            # AQI alerts
            if row["aqi"] >= 151:
                alerts.append(
                    f"Hour {hour}: Unhealthy air quality (AQI {row['aqi']:.0f})."
                )
            elif row["aqi"] >= 101:
                alerts.append(
                    f"Hour {hour}: Poor air quality (AQI {row['aqi']:.0f})."
                )

            # Temperature alert
            if row["temperature_c"] >= 40:
                alerts.append(
                    f"Hour {hour}: High temperature ({row['temperature_c']:.1f}°C)."
                )

            # Precipitation probability
            probability = row["precipitation_probability_percent"]

            # Handle model outputs represented as fractions (0–1)
            if probability <= 1:
                probability *= 100

            if probability >= 60:
                alerts.append(
                    f"Hour {hour}: High chance of precipitation ({probability:.1f}%)."
                )

            # Wind alert
            if row["wind_speed_mps"] >= 10:
                alerts.append(
                    f"Hour {hour}: Strong winds ({row['wind_speed_mps']:.1f} m/s)."
                )

        if not alerts:
            alerts.append("No significant weather alerts for the next 24 hours.")

        return alerts
