"""Local, paired check of exact comparison histories on one complete score table."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from . import ExactILPCertifier, FastExactCertifier, log_wealth_paths


def read_csv(path: Path) -> np.ndarray:
    """Strict wide input. Never infer that a nonnumeric model is an ID column."""
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream, strict=True)
        names = [s.strip() for s in next(rows, [])]
        skip = int(bool(names) and names[0].lower() in {"item", "item_id", "id"})
        if len(names) - skip < 2 or not all(names) or len(set(names)) != len(names):
            raise ValueError("Use a unique header per model and at least two models.")
        seen, body = set(), []
        for line, row in enumerate(rows, 2):
            if len(row) != len(names):
                raise ValueError(f"Row {line} has the wrong number of columns.")
            if skip:
                code = row[0].strip()
                if not code or code in seen:
                    raise ValueError(f"Row {line} needs a distinct item ID.")
                seen.add(code)
            try:
                vals = [float(x) for x in row[skip:]]
            except ValueError:
                raise ValueError(
                    f"Row {line} needs numeric scores for every model."
                ) from None
            if not all(0.0 <= x <= 1.0 for x in vals):
                raise ValueError(f"Row {line} has a score outside [0, 1].")
            body.append(vals)
    if not body:
        raise ValueError("Provide at least one item below the header.")
    return np.array(body)


def _run(certifier, evidence, alpha):
    start = perf_counter()
    solver = certifier(evidence.shape[1], alpha)
    history = [solver.update(row) for row in evidence]
    elapsed = perf_counter() - start
    return np.asarray(history), {
        "solver_seconds": elapsed,
        "ilp_solves": int(solver.n_ilp_solves),
        "unresolved": int(solver.n_unresolved),
        "failed": bool(solver.failed),
    }


def compare(scores, *, seed=1, looks=10, alpha=0.05, repeats=1):
    """Compare each directed decision on common, randomly ordered rows without retirement."""
    x = np.asarray(scores, dtype=float)
    if (
        x.ndim != 2
        or x.shape[0] == 0
        or x.shape[1] < 2
        or not np.all((x >= 0) & (x <= 1))
    ):
        raise ValueError(
            "Provide a complete items-by-models array of scores in [0, 1]."
        )
    if not 0 < alpha < 1 or not math.isfinite(x.shape[1] ** 2 / alpha):
        raise ValueError("Choose alpha in (0, 1) with a finite wealth cap.")
    if any(type(v) is not int or v < 1 for v in (looks, repeats)):
        raise ValueError("Choose positive integer looks and repeats.")
    n, m = x.shape
    count = min(n, looks)
    at = (np.arange(1, count + 1, dtype=np.int64) * n + count - 1) // count
    x = x[np.random.default_rng(seed).permutation(n)]
    start = perf_counter()
    evidence = log_wealth_paths(x, bet="mixture", population_size=n, at=at)
    update_seconds = perf_counter() - start
    methods = [("ilp", ExactILPCertifier), ("fast-ilp", FastExactCertifier)]
    runs = []
    for r in range(repeats):
        masks, record = {}, {}
        order = methods if r % 2 == 0 else methods[::-1]
        for name, solver in order:
            masks[name], record[name] = _run(solver, evidence, alpha)
        mismatch = masks["ilp"] != masks["fast-ilp"]
        diff = int(np.count_nonzero(mismatch))
        changed = np.flatnonzero(mismatch.any(axis=(1, 2)))
        paired = (update_seconds + record["ilp"]["solver_seconds"]) / (
            update_seconds + record["fast-ilp"]["solver_seconds"]
        )
        comparable = not diff and not any(
            s["failed"] or s["unresolved"] for s in record.values()
        )
        runs.append(
            {
                **record,
                "mismatches": diff,
                "first_different_item_count": int(at[changed[0]]) if diff else None,
                "speedup_including_updates": paired if comparable else None,
            }
        )
    return {
        "protocol": "fixed, mixture, no retirement",
        "items": int(n),
        "models": int(m),
        "seed": seed,
        "alpha": alpha,
        "looks": len(at),
        "decisions_per_run": len(at) * m * (m - 1),
        "shared_update_seconds": update_seconds,
        "runs": runs,
        "status": "match"
        if all(r["speedup_including_updates"] is not None for r in runs)
        else "inspect",
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo", action="store_true", help="Generate 600 items and 10 synthetic models"
    )
    source.add_argument(
        "--csv",
        type=Path,
        help="Wide CSV of scores in [0,1]. Optional first column named item, item_id or id",
    )
    p.add_argument("--seed", type=int, default=1, help="Random order seed (default 1)")
    p.add_argument(
        "--looks",
        type=int,
        default=10,
        help="Number of reports, capped at the item count (default 10)",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repeat in alternating solver order on the same evidence",
    )
    p.add_argument("--alpha", type=float, default=0.05)
    a = p.parse_args(argv)
    try:
        x = (
            read_csv(a.csv)
            if a.csv
            else (
                np.random.default_rng(42).random((600, 10)) < np.linspace(0.9, 0.2, 10)
            )
        )
        result = compare(
            x, seed=a.seed, looks=a.looks, repeats=a.repeats, alpha=a.alpha
        )
    except (OSError, ValueError, csv.Error) as err:
        p.error(str(err))
    print(
        json.dumps(
            {"input": "synthetic" if a.demo else "local", **result},
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
