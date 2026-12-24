
from typing import TypedDict
import pandas as pd


class WeatherState(TypedDict):
    recent_data: pd.DataFrame
    reference_data: pd.DataFrame
    forecast: pd.DataFrame
    alerts: list
    report: str
    drift_results: pd.DataFrame
