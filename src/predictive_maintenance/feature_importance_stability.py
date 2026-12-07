
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.inspection import permutation_importance

from predictive_maintenance.config import PROCESSED_DATA_DIR, REPORT_DIR


def run_feature_importance_stability():

    # 1. Load dataset
    data_path = PROCESSED_DATA_DIR / "train_FD001_with_RUL.csv"
    df = pd.read_csv(data_path)

    feature_columns = [
        "setting_1",
        "setting_2",
        "setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    X = df[feature_columns]
    y = df["RUL"]
    groups = df["engine_id"]

    seeds = [42, 123, 2026]

    # 2. Define models
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        ),
    }

    all_results = []

    # 3. Run experiments
    for seed in seeds:

        print(f"\nRunning split with seed {seed}...")

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.20,
            random_state=seed,
        )

        train_idx, val_idx = next(
            splitter.split(X, y, groups=groups)
        )

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        train_engines = set(groups.iloc[train_idx])
        val_engines = set(groups.iloc[val_idx])

        assert train_engines.isdisjoint(val_engines)

        for model_name, base_model in models.items():

            print(f"Training {model_name}...")

            model = base_model.__class__(
                n_estimators=100,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=1,
            )

            model.fit(X_train, y_train)

            print(f"Calculating permutation importance for {model_name}...")

            importance = permutation_importance(
                model,
                X_val,
                y_val,
                scoring="neg_mean_absolute_error",
                n_repeats=5,
                random_state=42,
                n_jobs=1,
            )

            for index, feature in enumerate(feature_columns):

                all_results.append({
                    "Seed": seed,
                    "Model": model_name,
                    "Feature": feature,
                    "Importance_Mean": importance.importances_mean[index],
                    "Importance_Std": importance.importances_std[index],
                })

    # 4. Combine results
    results_df = pd.DataFrame(all_results)

    # 5. Calculate stability summary
    summary_df = (
        results_df
        .groupby(["Model", "Feature"])
        .agg(
            Mean_Importance=("Importance_Mean", "mean"),
            Std_Importance=("Importance_Mean", "std"),
            Mean_Permutation_Std=("Importance_Std", "mean"),
        )
        .reset_index()
    )

    summary_df["Rank"] = (
        summary_df
        .groupby("Model")["Mean_Importance"]
        .rank(ascending=False, method="min")
    )

    summary_df = summary_df.sort_values(
        ["Model", "Rank"]
    )

    # 6. Save reports
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    runs_path = REPORT_DIR / "feature_importance_stability_runs.csv"
    summary_path = REPORT_DIR / "feature_importance_stability_summary.csv"

    results_df.to_csv(runs_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    # 7. Display top features
    print("\n--- Feature Importance Stability ---")

    for model_name in models:

        print(f"\n{model_name} - Top 10 Features")

        top_features = summary_df[
            summary_df["Model"] == model_name
        ].head(10)

        print(
            top_features[
                ["Feature", "Mean_Importance", "Std_Importance", "Rank"]
            ].round(4).to_string(index=False)
        )

    print(f"\nRuns saved: {runs_path}")
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    run_feature_importance_stability()
