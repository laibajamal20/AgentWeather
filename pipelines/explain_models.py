
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

from pipelines.train_models import (
    load_training_data,
    prepare_training_data,
    split_data
)


def explain_models():

    output_dir = Path("reports/shap")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_training_data()
    df, target_columns = prepare_training_data(df)

    train_df, val_df, test_df = split_data(df)

    feature_columns = [
        col for col in train_df.columns
        if col not in ["city", "timestamp"]
        and not col.startswith("target_")
    ]

    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)

    all_results = []

    for target in target_columns:

        print(f"\nExplaining {target}...")

        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, train_df[target])

        explainer = shap.TreeExplainer(model)

        # Explain a sample of validation records
        sample = X_val[:100]

        shap_values = explainer.shap_values(sample)

        importance = np.abs(shap_values).mean(axis=0)

        results = pd.DataFrame({
            "Feature": feature_columns,
            "Mean Absolute SHAP": importance
        }).sort_values(
            "Mean Absolute SHAP",
            ascending=False
        )

        results.insert(0, "Target", target)

        results.to_csv(
            output_dir / f"{target}_importance.csv",
            index=False
        )

        all_results.append(results)

        # Generate feature importance plot
        plt.figure(figsize=(10, 7))

        shap.summary_plot(
            shap_values,
            sample,
            feature_names=feature_columns,
            plot_type="bar",
            max_display=15,
            show=False
        )

        plt.title(f"SHAP Feature Importance: {target}")

        plt.tight_layout()

        plt.savefig(
            output_dir / f"{target}_shap.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print("Saved SHAP results.")

    combined = pd.concat(all_results, ignore_index=True)

    combined.to_csv(
        output_dir / "all_targets_shap_importance.csv",
        index=False
    )

    print("\nAll SHAP explanations completed!")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    explain_models()
