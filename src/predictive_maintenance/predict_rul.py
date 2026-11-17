
import joblib
import pandas as pd

from predictive_maintenance.config import MODEL_DIR


def predict_rul():

    # 1. Load saved model
    model_path = MODEL_DIR / "best_model.joblib"
    model_bundle = joblib.load(model_path)

    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]

    # 2. Load one engine's sensor readings
    data_path = (
        MODEL_DIR.parent
        / "data"
        / "processed"
        / "train_FD001_with_RUL.csv"
    )

    df = pd.read_csv(data_path)

    # 3. Select the latest reading of one engine
    engine_id = 1

    engine_data = df[df["engine_id"] == engine_id]
    latest_reading = engine_data.iloc[[-1]]

    # 4. Prepare input features
    X_input = latest_reading[feature_columns]

    # 5. Predict RUL
    prediction = model.predict(X_input)[0]

    print("\n--- Remaining Useful Life Prediction ---")
    print(f"Engine ID: {engine_id}")
    print(f"Current Cycle: {latest_reading['cycle'].iloc[0]}")
    print(f"Predicted RUL: {prediction:.2f} cycles")
    print(f"Actual RUL in dataset: {latest_reading['RUL'].iloc[0]} cycles")


if __name__ == "__main__":
    predict_rul()
