
import pandas as pd
import matplotlib.pyplot as plt

from predictive_maintenance.config import REPORT_DIR


def plot_feature_importance_stability():

    # 1. Load stability summary
    data_path = REPORT_DIR / "feature_importance_stability_summary.csv"
    df = pd.read_csv(data_path)

    # 2. Select top 10 features for each model
    rf_top = (
        df[df["Model"] == "Random Forest"]
        .sort_values("Rank")
        .head(10)
    )

    et_top = (
        df[df["Model"] == "Extra Trees"]
        .sort_values("Rank")
        .head(10)
    )

    # 3. Feature importance comparison
    comparison = pd.merge(
        rf_top[["Feature", "Mean_Importance"]],
        et_top[["Feature", "Mean_Importance"]],
        on="Feature",
        how="outer",
        suffixes=("_RF", "_ET"),
    ).fillna(0)

    comparison = comparison.sort_values(
        "Mean_Importance_RF",
        ascending=True,
    )

    plt.figure(figsize=(12, 7))

    plt.barh(
        comparison["Feature"],
        comparison["Mean_Importance_RF"],
        label="Random Forest",
        alpha=0.8,
    )

    plt.barh(
        comparison["Feature"],
        comparison["Mean_Importance_ET"],
        label="Extra Trees",
        alpha=0.8,
    )

    plt.xlabel("Mean Permutation Importance (MAE Increase)")
    plt.ylabel("Features")
    plt.title("Random Forest vs Extra Trees - Feature Importance")
    plt.legend()
    plt.tight_layout()

    comparison_path = REPORT_DIR / "feature_importance_stability_comparison.png"
    plt.savefig(comparison_path, dpi=300)
    plt.close()

    # 4. Stability comparison
    stability = pd.merge(
        rf_top[["Feature", "Std_Importance"]],
        et_top[["Feature", "Std_Importance"]],
        on="Feature",
        how="outer",
        suffixes=("_RF", "_ET"),
    ).fillna(0)

    stability = stability.sort_values(
        "Std_Importance_RF",
        ascending=True,
    )

    plt.figure(figsize=(12, 7))

    plt.barh(
        stability["Feature"],
        stability["Std_Importance_RF"],
        label="Random Forest",
        alpha=0.8,
    )

    plt.barh(
        stability["Feature"],
        stability["Std_Importance_ET"],
        label="Extra Trees",
        alpha=0.8,
    )

    plt.xlabel("Standard Deviation of Importance")
    plt.ylabel("Features")
    plt.title("Feature Importance Stability Comparison")
    plt.legend()
    plt.tight_layout()

    stability_path = REPORT_DIR / "feature_importance_stability_std.png"
    plt.savefig(stability_path, dpi=300)
    plt.close()

    # 5. Top 10 features comparison
    plt.figure(figsize=(12, 7))

    plt.plot(
        rf_top["Rank"],
        rf_top["Mean_Importance"],
        marker="o",
        label="Random Forest",
    )

    plt.plot(
        et_top["Rank"],
        et_top["Mean_Importance"],
        marker="s",
        label="Extra Trees",
    )

    plt.xlabel("Feature Rank")
    plt.ylabel("Mean Permutation Importance")
    plt.title("Top 10 Feature Importance Ranking")
    plt.xticks(range(1, 11))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    ranking_path = REPORT_DIR / "feature_importance_top10_ranking.png"
    plt.savefig(ranking_path, dpi=300)
    plt.close()

    print("\n--- Feature Importance Stability Graphs Generated ---")
    print(f"Comparison graph: {comparison_path}")
    print(f"Stability graph: {stability_path}")
    print(f"Ranking graph: {ranking_path}")


if __name__ == "__main__":
    plot_feature_importance_stability()
