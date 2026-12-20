"""A sensitivity check on five spread-out binary panels, with a smaller budget."""

import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from race import sample, schedule, evidence, run, SOURCES


SIZES = dict(arc=1172, gsm8k=1319, hellaswag=10042, mmlu=14042, winogrande=1267)


EXPECTED = dict(
    arc="d23444bbfbe1a8fa98b470ead1fb567ee00ca02c7fcfc8296c13d4b75eadb58c",
    gsm8k="c69d2240a5dc37fe0875ef806b45977aba5509b9975aef365effb538adcec290",
    winogrande="61427c77ed348238e8081c02ff81b9c6f95b305756095176ea5a21f7a5e8cb49",
    **{p: v[1] for p, v in SOURCES.items()},
)


def read(path, panel):
    u = np.load(path / f"{panel}.npz", allow_pickle=False)["scores"]
    if u.shape != (SIZES[panel], 395) or not np.isin(u, (0, 1)).all():
        raise ValueError("unexpected input")
    if hashlib.sha256(u.astype("int8").tobytes()).hexdigest() != EXPECTED[panel]:
        raise ValueError("wrong score matrix")
    order = np.argsort(-u.sum(0, dtype=float), kind="stable")
    return u[:, order[np.rint(np.linspace(0, 394, 15)).astype(int)]].astype(float)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--orders", type=int, default=100)
    args = p.parse_args()
    times = schedule(100000)
    with args.out.open("x", newline="") as f:
        writer = None
        for panel, n in SIZES.items():
            x = read(args.data, panel)
            for seed in range(2, 2 + args.orders):
                rng = np.random.default_rng([seed, n, 15])
                paths = evidence(sample(x, times, rng))
                for grid, path in paths.items():
                    row = run(path, times, x.mean(0))
                    del row["solver_seconds"]
                    row = dict(panel=panel, seed=seed, grid=grid, **row)
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
            print(panel, flush=True)


if __name__ == "__main__":
    main()
