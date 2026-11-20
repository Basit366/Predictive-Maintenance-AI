
import random

import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

from predictive_maintenance.config import PROCESSED_DATA_DIR, REPORT_DIR


RANDOM_SEED = 42
SPLIT_SEEDS = [42, 123, 2026]
ENGINE_COUNTS = [20, 40, 60, 80]
SUBSET_REPEATS = 5


def run_comparison():

    data_path = PROCESSED_DATA_DIR / "train_FD001_with_RUL.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    feature_columns = [
        "setting_1",
        "setting_2",
        "setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    X = df[feature_columns]
    y = df["RUL"]
    groups = df["engine_id"]

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=2,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=2,
        ),
    }

    all_results = []

    for split_seed in SPLIT_SEEDS:

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.20,
            random_state=split_seed,
        )

        train_idx, val_idx = next(
            splitter.split(X, y, groups=groups)
        )

        train_data = df.iloc[train_idx].copy()
        val_data = df.iloc[val_idx].copy()

        training_engines = sorted(
            train_data["engine_id"].unique().tolist()
        )

        validation_engines = set(
            val_data["engine_id"].unique()
        )

        assert set(training_engines).isdisjoint(validation_engines)

        X_val = val_data[feature_columns]
        y_val = val_data["RUL"]

        print(f"\nSplit seed: {split_seed}")
        print(f"Training engines available: {len(training_engines)}")
        print(f"Validation engines: {len(validation_engines)}")

        for engine_count in ENGINE_COUNTS:

            for repeat in range(SUBSET_REPEATS):

                rng = random.Random(
                    RANDOM_SEED
                    + split_seed * 1000
                    + engine_count * 100
                    + repeat
                )

                selected_engines = rng.sample(
                    training_engines,
                    engine_count,
                )

                subset = train_data[
                    train_data["engine_id"].isin(selected_engines)
                ]

                for model_name, model_template in models.items():

                    # Create a fresh model for every run.
                    model = model_template.__class__(
                        **model_template.get_params()
                    )

                    model.fit(
                        subset[feature_columns],
                        subset["RUL"],
                    )

                    predictions = model.predict(X_val)

                    mae = mean_absolute_error(y_val, predictions)
                    rmse = root_mean_squared_error(y_val, predictions)

                    all_results.append({
                        "model": model_name,
                        "split_seed": split_seed,
                        "training_engines": engine_count,
                        "repeat": repeat + 1,
                        "training_rows": len(subset),
                        "validation_engines": len(validation_engines),
                        "MAE": mae,
                        "RMSE": rmse,
                    })

                    print(
                        f"{model_name:14} | "
                        f"Engines: {engine_count:2} | "
                        f"Repeat: {repeat + 1} | "
                        f"MAE: {mae:.2f} | "
                        f"RMSE: {rmse:.2f}"
                    )

    results_df = pd.DataFrame(all_results)

    summary = results_df.groupby(
        ["model", "training_engines"]
    ).agg(
        runs=("MAE", "count"),
        mean_MAE=("MAE", "mean"),
        std_MAE=("MAE", "std"),
        mean_RMSE=("RMSE", "mean"),
        std_RMSE=("RMSE", "std"),
    ).reset_index()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = REPORT_DIR / "limited_data_model_comparison_runs.csv"
    summary_path = REPORT_DIR / "limited_data_model_comparison_summary.csv"

    results_df.to_csv(results_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n--- Limited Data Model Comparison ---")
    print(summary.round(2).to_string(index=False))

    print(f"\nDetailed results: {results_path}")
    print(f"Summary results: {summary_path}")


if __name__ == "__main__":
    run_comparison()
