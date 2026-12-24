
import pandas as pd
from pathlib import Path

results_path = Path("models/model_comparison_results.csv")
backup_path = Path("models/model_comparison_results_mixed_backup.csv")

# Preserve the original comparison file
df = pd.read_csv(results_path)
df.to_csv(backup_path, index=False)

# Keep classical validation results only
df = df[df["Model"] != "LSTM"].copy()

# Add the newly evaluated LSTM validation results
lstm_validation = [
    ["LSTM", "target_aqi", 13.1810, 15.5295, -1.0119, "Validation"],
    ["LSTM", "target_temperature_c", 1.7075, 2.0279, 0.6885, "Validation"],
    ["LSTM", "target_precipitation_mm", 0.0137, 0.0898, -0.0032, "Validation"],
    ["LSTM", "target_precipitation_probability_percent", 2.4193, 8.3544, 0.0192, "Validation"],
    ["LSTM", "target_humidity_percent", 11.6504, 14.2217, 0.5987, "Validation"],
    ["LSTM", "target_uv_index", 0.8122, 1.1392, 0.6733, "Validation"],
    ["LSTM", "target_wind_speed_mps", 0.6127, 0.7968, -0.1093, "Validation"],
    ["LSTM", "target_wind_direction_degrees", 58.1581, 75.7413, -0.4036, "Validation"],
]

lstm_df = pd.DataFrame(
    lstm_validation,
    columns=["Model", "Target", "MAE", "RMSE", "R2", "Evaluation Split"]
)

# Combine and save
combined = pd.concat([df, lstm_df], ignore_index=True)

model_order = ["Naive Baseline", "Ridge", "Random Forest", "SARIMAX", "LSTM"]
combined["Model"] = pd.Categorical(
    combined["Model"], categories=model_order, ordered=True
)
combined = combined.sort_values(["Target", "Model"]).reset_index(drop=True)
combined["Model"] = combined["Model"].astype(str)

combined.to_csv(results_path, index=False)

print("Model comparison consolidated successfully!")
print("Total rows:", len(combined))
print("Evaluation splits:", combined["Evaluation Split"].unique())
print("\nResults by model:")
print(combined.groupby("Model", observed=True).size())
print("\nSaved:", results_path)
print("Original backup:", backup_path)
