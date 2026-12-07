
import pandas as pd
import matplotlib.pyplot as plt

from predictive_maintenance.config import REPORT_DIR


def plot_limited_data_comparison():

    summary_path = (
        REPORT_DIR / "limited_data_model_comparison_summary.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Comparison summary not found: {summary_path}"
        )

    df = pd.read_csv(summary_path)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. MAE Comparison
    plt.figure(figsize=(9, 6))

    for model_name, group in df.groupby("model"):
        group = group.sort_values("training_engines")

        plt.plot(
            group["training_engines"],
            group["mean_MAE"],
            marker="o",
            linewidth=2,
            label=model_name,
        )

    plt.xlabel("Number of Training Engines")
    plt.ylabel("Mean MAE (Cycles)")
    plt.title("MAE Comparison: Random Forest vs Extra Trees")
    plt.xticks([20, 40, 60, 80])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    mae_path = REPORT_DIR / "limited_data_mae_comparison.png"
    plt.savefig(mae_path, dpi=300)
    plt.close()

    # 2. RMSE Comparison
    plt.figure(figsize=(9, 6))

    for model_name, group in df.groupby("model"):
        group = group.sort_values("training_engines")

        plt.plot(
            group["training_engines"],
            group["mean_RMSE"],
            marker="o",
            linewidth=2,
            label=model_name,
        )

    plt.xlabel("Number of Training Engines")
    plt.ylabel("Mean RMSE (Cycles)")
    plt.title("RMSE Comparison: Random Forest vs Extra Trees")
    plt.xticks([20, 40, 60, 80])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    rmse_path = REPORT_DIR / "limited_data_rmse_comparison.png"
    plt.savefig(rmse_path, dpi=300)
    plt.close()

    # 3. Stability Comparison using Standard Deviation of MAE
    plt.figure(figsize=(9, 6))

    for model_name, group in df.groupby("model"):
        group = group.sort_values("training_engines")

        plt.plot(
            group["training_engines"],
            group["std_MAE"],
            marker="o",
            linewidth=2,
            label=model_name,
        )

    plt.xlabel("Number of Training Engines")
    plt.ylabel("Standard Deviation of MAE")
    plt.title("Model Stability under Limited Training Data")
    plt.xticks([20, 40, 60, 80])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    stability_path = (
        REPORT_DIR / "limited_data_stability_comparison.png"
    )
    plt.savefig(stability_path, dpi=300)
    plt.close()

    print("\n--- Graph Generation Complete ---")
    print(f"MAE graph: {mae_path}")
    print(f"RMSE graph: {rmse_path}")
    print(f"Stability graph: {stability_path}")


if __name__ == "__main__":
    plot_limited_data_comparison()
