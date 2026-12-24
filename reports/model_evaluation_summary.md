# AgentWeather – Model Evaluation Summary

## 1. Evaluation Setup
All models were evaluated using the same chronological validation split. Performance was measured using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

The naive baseline uses the latest available observation as the next-24-hour prediction.

## 2. Models Evaluated
- Naive Baseline
- Ridge Regression
- Random Forest
- SARIMAX (temperature only)
- LSTM

## 3. Best Validation Models

| Forecast Target | Best Model |
|---|---|
| AQI | Naive Baseline |
| Temperature | Naive Baseline |
| Precipitation | Naive Baseline |
| Precipitation Probability | Naive Baseline |
| Humidity | Naive Baseline |
| UV Index | Naive Baseline |
| Wind Speed | Ridge Regression |
| Wind Direction | Naive Baseline |

## 4. Key Findings
The naive baseline achieved the lowest validation MAE for seven of the eight forecast targets. Ridge Regression performed best for wind speed.

Random Forest showed comparatively better temperature performance than the other trained models, but it did not outperform the naive baseline.

LSTM showed mixed results and did not outperform the naive baseline on any target using validation MAE.

SARIMAX was evaluated only for temperature and did not outperform the baseline.

## 5. Conclusion
The current experiments do not demonstrate consistent improvement over the naive baseline. The naive baseline will therefore remain the reference model, while Ridge Regression will be retained as a candidate for wind-speed forecasting.

Further improvements and evaluation are required before promoting trained models for operational forecasting.
