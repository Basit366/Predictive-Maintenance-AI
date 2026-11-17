
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from predictive_maintenance.config import (
    PROCESSED_DATA_DIR,
    REPORT_DIR,
)


def evaluate_model():

    # 1. Load dataset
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

    # 3. Split engines into training and testing groups
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # 4. Train a fresh model on training engines only
    model = ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        max_features=0.7,
        random_state=42,
        n_jobs=2,
    )

    model.fit(X_train, y_train)

    # 5. Predict on unseen test engines
    predictions = model.predict(X_test)

    # 6. Calculate evaluation metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)

    # 7. Save actual and predicted values
    results_df = pd.DataFrame({
        "Engine_ID": groups.iloc[test_idx].values,
        "Actual_RUL": y_test.values,
        "Predicted_RUL": predictions,
    })

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / "model_evaluation_results.csv"
    results_df.to_csv(csv_path, index=False)

    # 8. Create Actual vs Predicted graph
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.4)

    plt.plot(
        [0, max(y_test.max(), predictions.max())],
        [0, max(y_test.max(), predictions.max())],
        linestyle="--",
    )

    plt.xlabel("Actual RUL")
    plt.ylabel("Predicted RUL")
    plt.title("Actual vs Predicted RUL")
    plt.tight_layout()

    graph_path = REPORT_DIR / "actual_vs_predicted.png"
    plt.savefig(graph_path, dpi=300)
    plt.close()

    # 9. Display results
    print("\n--- Model Evaluation Results ---")
    print(f"Training engines: {groups.iloc[train_idx].nunique()}")
    print(f"Testing engines: {groups.iloc[test_idx].nunique()}")
    print(f"Training rows: {len(X_train):,}")
    print(f"Testing rows: {len(X_test):,}")

    print(f"\nMAE: {mae:.2f} cycles")
    print(f"RMSE: {rmse:.2f} cycles")

    print(f"\nResults saved: {csv_path}")
    print(f"Graph saved: {graph_path}")


if __name__ == "__main__":
    evaluate_model()
