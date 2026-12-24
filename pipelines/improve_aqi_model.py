
import numpy as np
import pandas as pd

from pathlib import Path
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pipelines.train_models import (
    load_training_data,
    prepare_training_data,
    split_data
)


def main():

    df = load_training_data()
    df, targets = prepare_training_data(df)

    train_df, val_df, test_df = split_data(df)

    target = "target_aqi"

    feature_columns = [
        col for col in train_df.columns
        if col not in ["city", "timestamp"]
        and not col.startswith("target_")
    ]

    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]

    y_train = train_df[target]
    y_val = val_df[target]

    baseline = val_df["aqi"]

    baseline_mae = mean_absolute_error(y_val, baseline)

    models = {
        "Ridge": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=1.0)
        ),

        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            )
        ),

        "Extra Trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesRegressor(
                n_estimators=300,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            )
        ),

        "Gradient Boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.03,
                max_depth=2,
                random_state=42
            )
        ),

        "Hist Gradient Boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42
            )
        )
    }

    results = []

    print("\nAQI baseline MAE:", round(baseline_mae, 4))

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        mae = mean_absolute_error(y_val, predictions)
        rmse = np.sqrt(mean_squared_error(y_val, predictions))
        r2 = r2_score(y_val, predictions)

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        print(
            f"MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f} | "
            f"R2: {r2:.4f}"
        )

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("MAE")

    print("\n--- AQI MODEL COMPARISON ---")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["Model"]
    best_mae = results_df.iloc[0]["MAE"]

    if best_mae < baseline_mae:

        best_model = models[best_name]

        output_dir = Path("models")
        output_dir.mkdir(exist_ok=True)

        model_path = output_dir / "best_aqi_model.joblib"

        joblib.dump(best_model, model_path)

        print("\nBest model:", best_name)
        print("Model saved:", model_path)
        print("Beats baseline: YES")

    else:
        print("\nNo trained model beat the naive baseline.")
        print("No model registered or saved.")

    results_df.to_csv(
        "models/aqi_model_experiments.csv",
        index=False
    )


if __name__ == "__main__":
    main()
