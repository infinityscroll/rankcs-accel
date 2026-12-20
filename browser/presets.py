"""Reproduce the two simulated count tables from the tinyBenchmarks tables.

Usage: python presets.py /path/to/data/processed > presets.json
"""

import json
import sys
from pathlib import Path

import numpy as np

# Locate the companion example in a checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "near_ties"))
from race import SOURCES, read, sample, schedule


def create(folder, name):
    source = np.load(folder / f"{name}.npz", allow_pickle=False)
    x = read(folder, name)
    m = x.shape[1]
    ids = np.argsort(-source["scores"].sum(0), kind="stable")[:m]
    labels = [str(q).replace("__", "/", 1) for q in source["models"][ids]]
    code, f = np.unique(x.astype(np.int64) @ (1 << np.arange(m)), return_counts=True)
    bits = ((code[:, None] >> np.arange(m)) & 1).astype(float)
    rng = np.random.default_rng([2, len(x)])
    t = schedule()
    counts = np.cumsum(rng.multinomial(np.diff(t, prepend=0), f / len(x)), axis=0)
    total = counts @ bits
    wins = sample(x, t, np.random.default_rng([2, len(x)]))
    if not np.array_equal(
        total[:, :, None] - total[:, None, :], wins - wins.swapaxes(-1, -2)
    ):
        raise ValueError("inconsistent re-created table")
    i, j = np.triu_indices(m, k=1)
    matrix = np.c_[t, total, wins[:, i, j]].astype(np.int64)
    return {"names": labels, "items": len(x), "counts": matrix.tolist()}


if __name__ == "__main__":
    print(
        json.dumps(
            {name: create(Path(sys.argv[1]), name) for name in SOURCES},
            separators=(",", ":"),
            ensure_ascii=True,
        )
    )
