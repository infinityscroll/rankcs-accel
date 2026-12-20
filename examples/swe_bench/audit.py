"""Check the stored ledgers with Python's standard library. Does not rerun a solver."""

import json
import sys
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
METHODS = ("bounds", "shortcut", "ilp", "fast-ilp")


def load(path, starts, pilot=False):
    result = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = r["seed"], r["method"]
        if (
            key in result
            or r["k"] != 3
            or r["every"] != 10
            or r["correct"] is not True
            or r["unique"] is not True
        ):
            raise ValueError(f"Inspect record {key}")
        if not (
            0 < r["reports"] <= 50
            and 0 < r["cells"] <= 5500
            and 0 < r["calls"] <= 282053
            and 0 <= r["cost"] <= 2186.531653
            and 0 < r["elapsed_seconds"] < float("inf")
        ):
            raise ValueError(f"Resource or timing field outside limits in {key}")
        if len(bytes.fromhex(r["trace"])) != 32 or len(bytes.fromhex(r["mask"])) != 32:
            raise ValueError(f"Invalid digest in {key}")
        if pilot and r["method"] == "ilp":
            q = r["pilot"]
            if (
                q["status"] != "match"
                or q["reports"] != r["reports"]
                or q["decisions"] != 110 * r["reports"]
            ):
                raise ValueError(f"Inspect paired replay {key}")
        result[key] = r
    if set(result) != {(seed, method) for seed in starts for method in METHODS}:
        raise ValueError("Unexpected seed or method coverage")
    for seed in starts:
        a, b = result[seed, "ilp"], result[seed, "fast-ilp"]
        for field in ("trace", "mask", "reports", "cells", "calls", "cost"):
            if a[field] != b[field]:
                raise ValueError(f"Exact solvers disagree on {seed} {field}")
    return result


def compare(stored, rerun):
    for key, r in stored.items():
        for name in (
            "seed",
            "k",
            "every",
            "method",
            "reports",
            "cells",
            "calls",
            "trace",
            "mask",
            "unique",
            "correct",
        ):
            if r[name] != rerun[key][name]:
                raise ValueError(f"Inspect {key} {name}")
        if not isclose(r["cost"], rerun[key]["cost"], abs_tol=1e-8, rel_tol=1e-13):
            raise ValueError(f"Inspect {key} cost")


def main():
    seeds = range(2, 102)
    ledger = load(HERE / "observed.jsonl", seeds)
    load(HERE / "shadow.jsonl", [102, 103], True)
    if len(sys.argv) > 1:
        fresh = load(Path(sys.argv[1]), seeds)
        compare(ledger, fresh)
        ledger = fresh
        print("Reproduced the recorded decisions, request masks and resource counts.")

    def vector(method, field):
        return [ledger[i, method][field] for i in seeds]

    for m in METHODS:
        print(
            m,
            {
                k: round(mean(vector(m, k)), 6)
                for k in ("cells", "calls", "cost", "elapsed_seconds")
            },
        )
    for k in ("cells", "calls", "cost"):
        change = [a - b for a, b in zip(vector("shortcut", k), vector("fast-ilp", k))]
        print(
            k,
            "reduction against shortcut",
            round(mean(change), 4),
            "median",
            round(median(change), 4),
            "win/tie/loss",
            sum(v > 0 for v in change),
            change.count(0),
            sum(v < 0 for v in change),
        )
    print("matched directions", 110 * sum(vector("ilp", "reports")))
    ratio = sum(vector("ilp", "elapsed_seconds")) / sum(
        vector("fast-ilp", "elapsed_seconds")
    )
    if not isfinite(ratio):
        raise ValueError("Invalid timing")
    print("reference loop / accelerated loop", round(ratio, 4))


if __name__ == "__main__":
    main()
