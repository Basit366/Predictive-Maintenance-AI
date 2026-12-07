
import pandas as pd
import matplotlib.pyplot as plt

from predictive_maintenance.config import REPORT_DIR


def analyze_engine_errors():

    # 1. Load evaluation results
    data_path = REPORT_DIR / "model_evaluation_results.csv"
    df = pd.read_csv(data_path)

    # 2. Calculate absolute prediction error
    df["Absolute_Error"] = (
        df["Actual_RUL"] - df["Predicted_RUL"]
    ).abs()

    # 3. Calculate error for each engine
    engine_results = (
        df.groupby("Engine_ID")
        .agg(
            Mean_Error=("Absolute_Error", "mean"),
            Max_Error=("Absolute_Error", "max"),
            Total_Readings=("Absolute_Error", "count"),
        )
        .reset_index()
        .sort_values("Mean_Error", ascending=False)
    )

    # 4. Create reports folder
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 5. Save CSV report
    csv_path = REPORT_DIR / "engine_error_summary.csv"
    engine_results.to_csv(csv_path, index=False)

    # 6. Select top 10 engines with highest average error
    top_engines = engine_results.head(10)

    # 7. Create bar chart
    plt.figure(figsize=(11, 6))

    plt.bar(
        top_engines["Engine_ID"].astype(str),
        top_engines["Mean_Error"],
    )

    plt.xlabel("Engine ID")
    plt.ylabel("Average Absolute Error (Cycles)")
    plt.title("Top 10 Engines with Highest Prediction Error")

    plt.tight_layout()

    graph_path = REPORT_DIR / "top_engine_errors.png"
    plt.savefig(graph_path, dpi=300)
    plt.close()

    # 8. Display results
    print("\n--- Engine-wise Error Analysis ---")
    print(
        engine_results.head(10)
        .round(2)
        .to_string(index=False)
    )

    print(f"\nCSV saved: {csv_path}")
    print(f"Graph saved: {graph_path}")


if __name__ == "__main__":
    analyze_engine_errors()
