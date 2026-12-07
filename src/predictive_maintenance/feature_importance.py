
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from predictive_maintenance.config import PROCESSED_DATA_DIR, REPORT_DIR


def run_feature_importance():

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

    # 4. Train model only on training data
    model = ExtraTreesRegressor(
        n_estimators=100,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=2,
    )

    model.fit(X_train, y_train)

    # 5. Evaluate on validation data
    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)
    rmse = root_mean_squared_error(y_val, predictions)

    # 6. Calculate feature importance
    importance_df = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": model.feature_importances_,
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False,
    )

    # 7. Save reports
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / "feature_importance.csv"
    importance_df.to_csv(csv_path, index=False)

    # 8. Create graph
    plt.figure(figsize=(12, 8))

    plt.barh(
        importance_df["Feature"],
        importance_df["Importance"],
    )

    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.title("Feature Importance - Validation Split")

    plt.gca().invert_yaxis()
    plt.tight_layout()

    graph_path = REPORT_DIR / "feature_importance.png"
    plt.savefig(graph_path, dpi=300)
    plt.close()

    # 9. Display results
    print("\n--- Dataset Split ---")
    print(f"Training engines: {len(train_engines)}")
    print(f"Validation engines: {len(val_engines)}")
    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_val):,}")

    print("\n--- Model Evaluation ---")
    print(f"MAE: {mae:.2f} cycles")
    print(f"RMSE: {rmse:.2f} cycles")

    print("\n--- Feature Importance Ranking ---")
    print(importance_df.round(4).to_string(index=False))

    print(f"\nCSV saved: {csv_path}")
    print(f"Graph saved: {graph_path}")


if __name__ == "__main__":
    run_feature_importance()
