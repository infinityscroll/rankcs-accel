"""Conditional comparison of betting rules on near-tied binary leaderboards."""

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from rankcs_accel import (
    FastExactCertifier,
    ExactILPCertifier,
    ShortcutCertifier,
    top_k_status,
)

SOURCES = {
    "mmlu": (14042, "59c5f28baac4b6277cc91f32e001d081c3dd5d1d3f110b60064690ef4023a361"),
    "hellaswag": (
        10042,
        "6c8585aeae346f078c58ea60307b46cdc28001f4bed19a1791c8730c35067179",
    ),
}
SOLVERS = dict(
    fast=FastExactCertifier, shortcut=ShortcutCertifier, ilp=ExactILPCertifier
)
DEFAULT = np.array([0.03, 0.06, 0.12, 0.25, 0.5])
SMALL = np.exp2(-np.arange(6, 13))


def read(folder, name):
    n, digest = SOURCES[name]
    x = np.load(folder / f"{name}.npz", allow_pickle=False)["scores"]
    if x.shape != (n, 395) or not np.isin(x, [0.0, 1.0]).all():
        raise ValueError("wrong input")
    if hashlib.sha256(x.astype("int8").tobytes()).hexdigest() != digest:
        raise ValueError("unexpected scores")
    indexes = np.argsort(-x.sum(0), kind="stable")[:20]
    return x[:, indexes].astype(float)


def schedule(limit=10**7):
    t = min(100, limit)
    out = [t]
    while t < limit:
        t = min((11 * t + 9) // 10, limit)
        out.append(t)
    return np.array(out)


def sample(x, times, rng):
    """Draw compressed joint row counts in nonoverlapping blocks."""
    m = x.shape[1]
    codes, counts = np.unique(
        x.astype(np.int64) @ (1 << np.arange(m)), return_counts=True
    )
    bits = ((codes[:, None] >> np.arange(m)) & 1).astype(float)
    probs = counts / len(x)
    mult = rng.multinomial(np.diff(times, prepend=0), probs)
    # float64 products here are sums of nonnegative integers below 2**53.
    wins = (bits[:, :, None] * (1 - bits[:, None, :])).reshape(len(bits), m * m)
    return np.cumsum(mult @ wins, axis=0).reshape(len(times), m, m)


def mixture(wins, grid):
    gains = wins[..., None] * np.log1p(grid) + wins.swapaxes(-1, -2)[
        ..., None
    ] * np.log1p(-grid)
    out = logsumexp(gains, axis=-1) - np.log(len(grid))
    j = np.arange(wins.shape[-1])
    out[..., j, j] = -np.inf
    return out


def evidence(wins):
    default = mixture(wins, DEFAULT)
    small = mixture(wins, SMALL)
    return {"default": default, "extended": np.logaddexp(default, small) - np.log(2)}


def run(e, times, means, solver="fast", k=5, alpha=0.05):
    m = len(means)
    truth = means[:, None] > means[None, :]
    expected = np.zeros(m, bool)
    expected[np.argsort(-means, kind="stable")[:k]] = True
    if means[expected].min() <= means[~expected].max():
        raise ValueError("cutoff tie")
    history = []
    anywrong = False
    returned = correct = False
    t0 = time.perf_counter()
    c = SOLVERS[solver](m, alpha)
    for t, log_wealth in zip(times, e):
        d = c.update(log_wealth)
        history.append(d.copy())
        anywrong |= bool(np.any(d & ~truth))
        if c.failed:
            break
        status = top_k_status(d, k)
        if (status != 0).all():
            returned = True
            correct = bool(np.array_equal(status > 0, expected))
            break
    seconds = time.perf_counter() - t0
    rows = np.packbits(np.asarray(history), axis=None).tobytes()
    return dict(
        returned=int(returned),
        correct=int(correct),
        wrong_pair=int(anywrong),
        failed=int(c.failed),
        unresolved=int(getattr(c, "n_unresolved", 0)),
        reports=len(history),
        capped=int(t if returned else times[-1]),
        integer_solves=int(getattr(c, "n_ilp_solves", 0)),
        history=hashlib.sha256(rows).hexdigest(),
        solver_seconds=seconds,
    )


def one(x, name, seed, solvers):
    times = schedule()
    rng = np.random.default_rng([seed, SOURCES[name][0]])
    start = time.perf_counter()
    wins = sample(x, times, rng)
    paths = evidence(wins)
    evidence_seconds = time.perf_counter() - start
    result = []
    for grid, e in paths.items():
        for solver in solvers:
            item = run(e, times, x.mean(0), solver)
            result.append(
                dict(
                    panel=name,
                    seed=seed,
                    grid=grid,
                    solver=solver,
                    evidence_seconds=evidence_seconds,
                    **item,
                )
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, default=2)
    p.add_argument("--orders", type=int, default=1)
    p.add_argument(
        "--solvers", nargs="+", choices=SOLVERS, default=["fast", "shortcut"]
    )
    p.add_argument("--panels", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = p.parse_args()
    if args.orders < 1 or args.first < 0:
        p.error("choose positive order count and nonnegative first seed")
    panels = {k: read(args.data, k) for k in args.panels}
    with args.out.open("x", newline="") as f:
        writer = None
        for seed in range(args.first, args.first + args.orders):
            for name, x in panels.items():
                rows = one(x, name, seed, args.solvers)
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(rows[0]), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                print(
                    name,
                    seed,
                    [
                        (
                            r["solver"],
                            r["grid"],
                            r["capped"],
                            r["correct"],
                            r["failed"],
                            r["unresolved"],
                            r["integer_solves"],
                            round(r["solver_seconds"], 3),
                        )
                        for r in rows
                    ],
                    round(rows[0]["evidence_seconds"], 3),
                    flush=True,
                )


if __name__ == "__main__":
    main()
