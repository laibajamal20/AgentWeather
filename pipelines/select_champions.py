
import pandas as pd
from pathlib import Path

comparison_path = Path("reports/aligned_model_comparison.csv")
output_path = Path("reports/model_champions.csv")

df = pd.read_csv(comparison_path)

champions = []

for target, group in df.groupby("Target"):

    # Exclude direction R2 because circular R2 is undefined.
    group = group.dropna(subset=["RMSE"])

    # Select the model with the lowest validation RMSE.
    winner = group.loc[group["RMSE"].idxmin()]

    baseline = group[group["Model"] == "Naive Baseline"]

    baseline_rmse = (
        baseline.iloc[0]["RMSE"]
        if not baseline.empty
        else None
    )

    beats_baseline = (
        winner["Model"] == "Naive Baseline"
        or (
            baseline_rmse is not None
            and winner["RMSE"] < baseline_rmse
        )
    )

    champions.append({
        "Metric": target.replace("target_", ""),
        "Selected Model": winner["Model"],
        "Validation MAE": winner["MAE"],
        "Validation RMSE": winner["RMSE"],
        "Validation R2": winner["R2"],
        "Beats Naive Baseline": beats_baseline
    })

champions_df = pd.DataFrame(champions)

output_path.parent.mkdir(exist_ok=True)
champions_df.to_csv(output_path, index=False)

print("\n--- Selected Model Champions ---")
print(champions_df.to_string(index=False))

print("\nSaved:", output_path)
