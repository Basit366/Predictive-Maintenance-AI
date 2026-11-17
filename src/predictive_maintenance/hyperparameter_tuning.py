
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

from predictive_maintenance.config import PROCESSED_DATA_DIR, REPORT_DIR


def run_hyperparameter_tuning():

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

    # 2. Split by engine
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, val_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]
    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    # 3. Define model configurations
    configurations = []

    for model_name, model_class in [
        ("Random Forest", RandomForestRegressor),
        ("Extra Trees", ExtraTreesRegressor),
    ]:
        for n_estimators in [100, 200]:
            for min_samples_leaf in [1, 2, 4]:
                for max_features in [0.7, 1.0]:

                    configurations.append({
                        "model_name": model_name,
                        "model_class": model_class,
                        "n_estimators": n_estimators,
                        "min_samples_leaf": min_samples_leaf,
                        "max_features": max_features,
                    })

    # 4. Train and evaluate configurations
    results = []

    for index, config in enumerate(configurations, start=1):

        model = config["model_class"](
            n_estimators=config["n_estimators"],
            min_samples_leaf=config["min_samples_leaf"],
            max_features=config["max_features"],
            random_state=42,
            n_jobs=2,
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        mae = mean_absolute_error(y_val, predictions)
        rmse = root_mean_squared_error(y_val, predictions)

        results.append({
            "model": config["model_name"],
            "n_estimators": config["n_estimators"],
            "min_samples_leaf": config["min_samples_leaf"],
            "max_features": config["max_features"],
            "MAE_cycles": mae,
            "RMSE_cycles": rmse,
        })

        print(
            f"Completed {index}/{len(configurations)}: "
            f"{config['model_name']} | MAE: {mae:.2f}"
        )

    # 5. Sort results
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="MAE_cycles"
    ).reset_index(drop=True)

    # 6. Save reports
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "hyperparameter_tuning_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\n--- Top 10 Configurations ---")
    print(results_df.head(10).round(3).to_string(index=False))

    print(f"\nAll results saved to: {output_path}")


if __name__ == "__main__":
    run_hyperparameter_tuning()
