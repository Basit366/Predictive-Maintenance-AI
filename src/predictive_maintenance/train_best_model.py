
import pandas as pd
import joblib

from sklearn.ensemble import ExtraTreesRegressor

from predictive_maintenance.config import (
    PROCESSED_DATA_DIR,
    MODEL_DIR,
)


def train_best_model():

    # 1. Load processed dataset
    data_path = PROCESSED_DATA_DIR / "train_FD001_with_RUL.csv"
    df = pd.read_csv(data_path)

    # 2. Select input features
    feature_columns = [
        "setting_1",
        "setting_2",
        "setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    X = df[feature_columns]
    y = df["RUL"]

    # 3. Create best model
    model = ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        max_features=0.7,
        random_state=42,
        n_jobs=2,
    )

    # 4. Train model on complete dataset
    model.fit(X, y)

    # 5. Create model directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 6. Save model and feature information
    model_bundle = {
        "model": model,
        "feature_columns": feature_columns,
        "model_name": "Extra Trees",
        "n_estimators": 200,
        "min_samples_leaf": 2,
        "max_features": 0.7,
    }

    model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(model_bundle, model_path)

    print("\n--- Best Model Training Complete ---")
    print(f"Training rows: {len(X):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Model: Extra Trees")
    print(f"Saved model: {model_path}")


if __name__ == "__main__":
    train_best_model()
