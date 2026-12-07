"""Full experiment pipeline: model comparison, limited-data study, significance test, plots.

All numbers (official test AND limited-data) are measured the same way:
prediction at the LAST observed cycle of each of the 100 official test engines.

Run:  PYTHONPATH=src python -m predictive_maintenance.run_experiments
"""
import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import RUL_CAP, add_rul, load_raw, make_features, metrics


def get_models(trees=300):
    return {
        "Ridge (baseline)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(trees, min_samples_leaf=3, n_jobs=-1, random_state=42),
        "ExtraTrees": ExtraTreesRegressor(trees, min_samples_leaf=3, n_jobs=-1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=42),
    }


def prepare(raw_dir, subset):
    train, test, rul = load_raw(raw_dir, subset)
    train, feats = make_features(add_rul(train))
    test_f, _ = make_features(test)
    test_last = test_f.groupby("unit").tail(1).sort_values("unit")
    y_test = rul["rul"].clip(upper=RUL_CAP).to_numpy()
    return train, feats, test_last, y_test


def official_eval(models, train, feats, test_last, y_test):
    rows, preds, fitted = [], {}, {}
    for name, m in models.items():
        m = clone(m).fit(train[feats], train["RUL"])
        p = m.predict(test_last[feats])
        rows.append({"model": name, **metrics(y_test, p)})
        preds[name], fitted[name] = p, m
    return pd.DataFrame(rows), preds, fitted


def limited_eval(models, train, feats, test_last, y_test, sizes, repeats, seed=42):
    units, rng, rows = train["unit"].unique(), np.random.default_rng(seed), []
    for n in sizes:
        for r in range(repeats):
            sub = rng.choice(units, n, replace=False)  # same engines for every model
            d = train[train["unit"].isin(sub)]
            for name, m in models.items():
                p = clone(m).fit(d[feats], d["RUL"]).predict(test_last[feats])
                rows.append({"n_engines": n, "repeat": r, "model": name, **metrics(y_test, p)})
        print(f"  limited-data: {n} engines done")
    return pd.DataFrame(rows)


def significance(runs, ref="RandomForest"):
    piv = runs.pivot_table(index=["n_engines", "repeat"], columns="model", values="RMSE")
    return pd.DataFrame([
        {"model": m, f"mean_RMSE_diff_vs_{ref}": (piv[m] - piv[ref]).mean(),
         "wilcoxon_p": wilcoxon(piv[m], piv[ref]).pvalue}
        for m in piv.columns if m != ref])


def make_plots(off, runs, preds, y_test, best, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    off.set_index("model")["RMSE"].plot.bar(ax=ax, rot=20)
    ax.set_ylabel("RMSE (cycles)"); ax.set_title("Official test set: RMSE per model")
    fig.tight_layout(); fig.savefig(out / "official_rmse.png", dpi=150); plt.close(fig)

    s = runs.groupby(["n_engines", "model"])["RMSE"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, d in s.groupby("model"):
        ax.errorbar(d["n_engines"], d["mean"], yerr=d["std"], marker="o", capsize=3, label=name)
    ax.set_xlabel("Number of training engines"); ax.set_ylabel("RMSE (cycles)")
    ax.set_title("Limited failure data: RMSE vs training size"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "limited_data_rmse.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test, preds[best], s=14)
    ax.plot([0, RUL_CAP], [0, RUL_CAP], "r--")
    ax.set_xlabel("Actual RUL"); ax.set_ylabel("Predicted RUL"); ax.set_title(f"{best}: predicted vs actual")
    fig.tight_layout(); fig.savefig(out / "pred_vs_actual.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw"); ap.add_argument("--subset", default="FD001")
    ap.add_argument("--reports", default="reports"); ap.add_argument("--models", default="models")
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 40, 60, 80])
    ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--trees", type=int, default=300)
    a = ap.parse_args()
    rep, mod = Path(a.reports), Path(a.models)
    rep.mkdir(exist_ok=True); mod.mkdir(exist_ok=True)

    train, feats, test_last, y_test = prepare(a.raw, a.subset)
    models = get_models(a.trees)
    print("Official test evaluation...")
    off, preds, fitted = official_eval(models, train, feats, test_last, y_test)
    print(off.round(2).to_string(index=False))
    off.to_csv(rep / "official_test_results.csv", index=False)

    best = off.sort_values("RMSE").iloc[0]["model"]
    joblib.dump({"model": fitted[best], "features": feats, "name": best, "subset": a.subset}, mod / "best_model.joblib")
    print(f"Best model: {best} (saved to {mod / 'best_model.joblib'})")

    print("Limited-data experiments...")
    runs = limited_eval(models, train, feats, test_last, y_test, a.sizes, a.repeats)
    runs.to_csv(rep / "limited_data_runs.csv", index=False)
    summ = runs.groupby(["n_engines", "model"])[["MAE", "RMSE"]].agg(["mean", "std"]).round(2)
    summ.to_csv(rep / "limited_data_summary.csv"); print(summ)
    sig = significance(runs); sig.to_csv(rep / "significance_vs_randomforest.csv", index=False)
    print(sig.round(4).to_string(index=False))
    make_plots(off, runs, preds, y_test, best, rep)
    print("Done. Reports in", rep)


if __name__ == "__main__":
    main()
