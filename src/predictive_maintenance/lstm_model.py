"""Optional deep model: 2-layer GRU on a sliding window of sensor readings.
Needs `pip install torch`.   Run: PYTHONPATH=src python -m predictive_maintenance.lstm_model [--n-engines 40]
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import RUL_CAP, add_rul, load_raw, metrics, sensor_cols


def engine_windows(a, L):
    pad = np.vstack([np.repeat(a[:1], L - 1, axis=0), a])  # left-pad short histories
    return np.stack([pad[t:t + L] for t in range(len(a))])


class GRUReg(nn.Module):
    def __init__(self, n_in, h=64):
        super().__init__()
        self.gru = nn.GRU(n_in, h, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(h, 1)

    def forward(self, x):
        o, _ = self.gru(x)
        return self.fc(o[:, -1]).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw"); ap.add_argument("--subset", default="FD001")
    ap.add_argument("--window", type=int, default=30); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-engines", type=int, default=0, help="0 = all training engines")
    a = ap.parse_args()
    torch.manual_seed(42); np.random.seed(42)

    train, test, rul = load_raw(a.raw, a.subset)
    train = add_rul(train)
    if a.n_engines:
        keep = np.random.default_rng(42).choice(train["unit"].unique(), a.n_engines, replace=False)
        train = train[train["unit"].isin(keep)]
    cols = sensor_cols()
    lo, hi = train[cols].min(), train[cols].max()
    norm = lambda d: ((d[cols] - lo) / (hi - lo + 1e-9)).to_numpy("float32")

    X, y = [], []
    for _, g in train.groupby("unit"):
        X.append(engine_windows(norm(g), a.window)); y.append(g["RUL"].to_numpy("float32") / RUL_CAP)
    X, y = torch.tensor(np.concatenate(X)), torch.tensor(np.concatenate(y))
    Xt = torch.tensor(np.stack([engine_windows(norm(g), a.window)[-1] for _, g in test.groupby("unit")]))
    y_test = rul["rul"].clip(upper=RUL_CAP).to_numpy()

    model = GRUReg(len(cols)); opt = torch.optim.Adam(model.parameters(), 1e-3); loss_fn = nn.MSELoss()
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            opt.zero_grad(); loss = loss_fn(model(X[idx]), y[idx]); loss.backward(); opt.step()
        if (ep + 1) % 5 == 0:
            print(f"epoch {ep + 1}/{a.epochs} loss {loss.item():.4f}")
    model.eval()
    with torch.no_grad():
        p = model(Xt).numpy() * RUL_CAP
    res = {"model": "GRU", "n_engines": a.n_engines or train["unit"].nunique(), **metrics(y_test, p)}
    print(res); pd.DataFrame([res]).to_csv("reports/gru_results.csv", index=False)


if __name__ == "__main__":
    main()
