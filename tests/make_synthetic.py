"""Creates fake C-MAPSS-format files in data/raw for a smoke test (NOT real results)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw"); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
base, trend = rng.uniform(10, 500, 21), rng.uniform(-1, 1, 21) * 20
const = [0, 4, 5, 9, 15, 17, 18]


def engine(u, n):
    t = np.arange(1, n + 1); deg = ((t / n) ** 2)[:, None]
    s = base + trend * deg + rng.normal(0, 1, (n, 21))
    s[:, const] = base[const]
    op = np.hstack([rng.normal(0, .002, (n, 2)), np.full((n, 1), 100.)])
    return pd.DataFrame(np.hstack([np.full((n, 1), u), t[:, None], op, s]))


train = pd.concat([engine(u, int(rng.integers(130, 350))) for u in range(1, 101)])
tests, ruls = [], []
for u in range(1, 101):
    n = int(rng.integers(130, 350)); cut = int(n * rng.uniform(.4, .9))
    tests.append(engine(u, n).iloc[:cut]); ruls.append(n - cut)
for name, d in [("train_FD001.txt", train), ("test_FD001.txt", pd.concat(tests))]:
    d[[0, 1]] = d[[0, 1]].astype(int); d.to_csv(out / name, sep=" ", header=False, index=False)
pd.Series(ruls).to_csv(out / "RUL_FD001.txt", header=False, index=False)
