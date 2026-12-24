
import pandas as pd

df = pd.read_csv("models/model_comparison_results.csv")

# Exclude SARIMAX from targets it was not evaluated on.
# Select the lowest-MAE model for each target.
winners = (
    df.sort_values(["Target", "MAE"])
      .groupby("Target", as_index=False)
      .first()
)

print("\nBEST MODEL PER TARGET (Lowest Validation MAE)")
print(
    winners[["Target", "Model", "MAE", "RMSE", "R2"]]
    .to_string(index=False)
)

winners.to_csv("models/best_models_per_target.csv", index=False)

print("\nSaved: models/best_models_per_target.csv")
