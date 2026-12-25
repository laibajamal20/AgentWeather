
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from lime.lime_tabular import LimeTabularExplainer

from pipelines.train_models import (
    load_training_data,
    prepare_training_data,
    split_data
)


def explain_models():

    shap_dir = Path("reports/shap")
    lime_dir = Path("reports/lime")

    shap_dir.mkdir(parents=True, exist_ok=True)
    lime_dir.mkdir(parents=True, exist_ok=True)

    df = load_training_data()
    df, target_columns = prepare_training_data(df)

    train_df, val_df, test_df = split_data(df)

    feature_columns = [
        col for col in train_df.columns
        if col not in ["city", "timestamp"]
        and not col.startswith("target_")
    ]

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(train_df[feature_columns])
    X_val = imputer.transform(val_df[feature_columns])

    lime_explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_columns,
        mode="regression",
        discretize_continuous=True,
        random_state=42
    )

    all_results = []

    for target in target_columns:

        print(f"\nExplaining {target}...")

        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, train_df[target])

        # SHAP explanation
        shap_explainer = shap.TreeExplainer(model)
        sample = X_val[:100]

        shap_values = shap_explainer.shap_values(sample)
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
            shap_dir / f"{target}_importance.csv",
            index=False
        )

        all_results.append(results)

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
            shap_dir / f"{target}_shap.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        # LIME explanation
        lime_index = min(0, len(X_val) - 1)

        explanation = lime_explainer.explain_instance(
            X_val[lime_index],
            model.predict,
            num_features=15
        )

        explanation.save_to_file(
            str(lime_dir / f"{target}_lime.html")
        )

        lime_results = pd.DataFrame(
            explanation.as_list(),
            columns=["Feature", "LIME Contribution"]
        )

        lime_results.insert(0, "Target", target)

        lime_results.to_csv(
            lime_dir / f"{target}_lime.csv",
            index=False
        )

        print(f"SHAP and LIME saved for {target}.")

    combined = pd.concat(all_results, ignore_index=True)

    combined.to_csv(
        shap_dir / "all_targets_shap_importance.csv",
        index=False
    )

    print("\nAll SHAP and LIME explanations completed!")
    print("SHAP results:", shap_dir)
    print("LIME results:", lime_dir)


if __name__ == "__main__":
    explain_models()
