"""Data loading, RUL labelling, feature engineering and metrics for NASA C-MAPSS (FD001)."""
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
CONSTANT_FD001 = ["op3", "s1", "s5", "s6", "s10", "s16", "s18", "s19"]  # no information in FD001
RUL_CAP = 125  # piece-wise linear RUL: a new engine is "healthy" until degradation starts


def load_raw(raw_dir, subset="FD001"):
    raw = Path(raw_dir)
    read = lambda n: pd.read_csv(raw / n, sep=r"\s+", header=None, names=COLS)
    rul = pd.read_csv(raw / f"RUL_{subset}.txt", header=None, names=["rul"])
    return read(f"train_{subset}.txt"), read(f"test_{subset}.txt"), rul


def add_rul(train, cap=RUL_CAP):
    train = train.copy()
    last = train.groupby("unit")["cycle"].transform("max")
    train["RUL"] = (last - train["cycle"]).clip(upper=cap)
    return train


def sensor_cols():
    return [c for c in COLS[2:] if c not in CONSTANT_FD001]


def make_features(df, window=30, lag=10):
    """Per-engine temporal features: raw value, rolling mean/std, change over `lag` cycles."""
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    cols = sensor_cols()
    g = df.groupby("unit")[cols]
    mean = g.rolling(window, min_periods=1).mean().reset_index(level=0, drop=True).add_suffix("_mean")
    std = (g.rolling(window, min_periods=2).std().reset_index(level=0, drop=True)
           .fillna(0).add_suffix("_std"))
    delta = (df[cols] - g.shift(lag)).fillna(0).add_suffix(f"_d{lag}")
    out = pd.concat([df, mean, std, delta], axis=1)
    feats = ["cycle"] + cols + list(mean.columns) + list(std.columns) + list(delta.columns)
    return out, feats


def metrics(y_true, y_pred):
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    nasa = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum()
    return {"MAE": float(np.abs(d).mean()), "RMSE": float(np.sqrt((d ** 2).mean())), "NASA": float(nasa)}
