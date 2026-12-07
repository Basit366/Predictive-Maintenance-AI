
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.inspection import permutation_importance

from predictive_maintenance.config import PROCESSED_DATA_DIR, REPORT_DIR


def compare_feature_importance():

    # 1. Load processed dataset
    data_path = PROCESSED_DATA_DIR / "train_FD001_with_RUL.csv"
    df = pd.read_csv(data_path)

    # 2. Select features and target
    feature_columns = [
        "setting_1",
        "setting_2",
        "setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    X = df[feature_columns]
    y = df["RUL"]
    groups = df["engine_id"]

    # 3. Split data by engine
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

    train_engines = set(groups.iloc[train_idx])
    val_engines = set(groups.iloc[val_idx])

    assert train_engines.isdisjoint(val_engines)

    # 4. Define models
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=2,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=2,
        ),
    }

    all_importance = []
    evaluation_results = []

    # 5. Train and evaluate both models
    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        mae = mean_absolute_error(y_val, predictions)
        rmse = root_mean_squared_error(y_val, predictions)

        evaluation_results.append({
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
        })

        # 6. Calculate permutation importance
        importance = permutation_importance(
            model,
            X_val,
            y_val,
            scoring="neg_mean_absolute_error",
            n_repeats=5,
            random_state=42,
            n_jobs=2,
        )

        importance_df = pd.DataFrame({
            "Feature": feature_columns,
            "Importance_Mean": importance.importances_mean,
            "Importance_Std": importance.importances_std,
            "Model": model_name,
        })

        all_importance.append(importance_df)

    # 7. Combine importance results
    combined_df = pd.concat(
        all_importance,
        ignore_index=True,
    )

    comparison_df = combined_df.pivot(
        index="Feature",
        columns="Model",
        values="Importance_Mean",
    ).reset_index()

    comparison_df.columns.name = None

    # 8. Save reports
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    importance_path = REPORT_DIR / "permutation_feature_importance.csv"
    evaluation_path = REPORT_DIR / "feature_importance_model_comparison.csv"

    combined_df.to_csv(importance_path, index=False)

    pd.DataFrame(evaluation_results).to_csv(
        evaluation_path,
        index=False,
    )

    # 9. Select top 10 features across both models
    top_features = (
        combined_df.groupby("Feature")["Importance_Mean"]
        .mean()
        .nlargest(10)
        .index
    )

    plot_df = comparison_df[
        comparison_df["Feature"].isin(top_features)
    ].copy()

    plot_df = plot_df.sort_values(
        by="Extra Trees",
        ascending=True,
    )

    # 10. Create comparison graph
    ax = plot_df.set_index("Feature")[
        ["Random Forest", "Extra Trees"]
    ].plot(
        kind="barh",
        figsize=(11, 7),
    )

    ax.set_xlabel("Permutation Importance (MAE increase)")
    ax.set_ylabel("Features")
    ax.set_title("Random Forest vs Extra Trees - Feature Importance")

    plt.tight_layout()

    graph_path = REPORT_DIR / "permutation_feature_importance.png"
    plt.savefig(graph_path, dpi=300)
    plt.close()

    # 11. Display results
    print("\n--- Dataset Split ---")
    print(f"Training engines: {len(train_engines)}")
    print(f"Validation engines: {len(val_engines)}")

    print("\n--- Model Evaluation ---")
    print(
        pd.DataFrame(evaluation_results)
        .round(3)
        .to_string(index=False)
    )

    print("\n--- Top 10 Feature Importance ---")
    print(
        plot_df.round(5).to_string(index=False)
    )

    print(f"\nImportance CSV: {importance_path}")
    print(f"Evaluation CSV: {evaluation_path}")
    print(f"Graph: {graph_path}")


if __name__ == "__main__":
    compare_feature_importance()
