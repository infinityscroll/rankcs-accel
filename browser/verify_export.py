"""Replay a private browser export against Python without sending any data."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from rankcs_accel import (
    ExactILPCertifier,
    FastExactCertifier,
    ShortcutCertifier,
    log_wealth_paths,
    rank_intervals,
)
from rankcs_accel.check import read_csv


def require(value):
    if not value:
        raise ValueError("Invalid or inconsistent full report, table, or settings")


def imported(r, path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        names = [name.strip() for name in next(csv.reader(f, strict=True), [])]
    if names and names[0].lower() in ("item", "item_id", "id"):
        names = names[1:]
    x = read_csv(path)
    n, m = x.shape
    order = r["row_order_zero_based"]
    require(names == r["names"] and m == r["models"] and n == r["items"] and m <= 40)
    require(
        len(order) == n
        and all(type(i) is int for i in order)
        and sorted(order) == list(range(n))
    )
    require(r["sampling"] == "uniform-without-replacement" and r["bets"] == "default")
    u = x[order]
    reports = min(n, 100)
    times = (np.arange(1, reports + 1, dtype=np.int64) * n + reports - 1) // reports
    means = u[: r["selected"]["t"]].mean(0)
    return times, means, log_wealth_paths(u, bet="mixture", population_size=n, at=times)


def preset(r):
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "examples" / "near_ties")
    )
    from race import evidence

    p = json.loads(Path(__file__).with_name("presets.json").read_text())[r["source"]]
    require(
        r["sampling"] == "iid-replay-seed-2" and r["bets"] in ("reserve", "default")
    )
    require(p["names"] == r["names"] and p["items"] == r["items"])
    m = len(p["names"])
    require(r["models"] == m)
    raw = np.array(p["counts"])
    i, j = np.triu_indices(m, k=1)
    wins = np.zeros((len(raw), m, m))
    wins[:, i, j] = raw[:, 1 + m :]
    wins[:, j, i] = wins[:, i, j] + raw[:, 1 + j] - raw[:, 1 + i]
    row = raw[r["selected"]["report"] - 1]
    return (
        raw[:, 0],
        row[1 : 1 + m] / row[0],
        evidence(wins)["extended" if r["bets"] == "reserve" else "default"],
    )


def verify(r, path=None, fast=False):
    require(r["schema"] == "rankcs-accel.browser.v1" and r["alpha"] == 0.05)
    require(r["source"] in ("mmlu", "hellaswag", "imported"))
    require((r["source"] == "imported") == (path is not None))
    times, means, logs = imported(r, path) if path else preset(r)
    m = r["models"]
    k = r["top"]
    require(
        1 <= k < m
        and len(r["history"]) == len(times) == len(logs) == r["reports"]
        and times.tolist() == r["schedule"]
    )
    selected = r["selected"]
    require(
        1 <= selected["report"] <= len(times)
        and times[selected["report"] - 1] == selected["t"]
    )
    require(
        np.asarray(r["mean_scores"]).shape == (m,)
        and np.allclose(means, r["mean_scores"], rtol=1e-12, atol=1e-14)
    )
    solvers = {
        "screen": (FastExactCertifier if fast else ExactILPCertifier)(m, 0.05),
        "shortcut": ShortcutCertifier(m, 0.05),
    }
    mismatch = unfinished = 0
    whole = r["whole_stream"]
    first = {method: None for method in solvers}
    for index, (wealth, record) in enumerate(zip(logs, r["history"]), 1):
        for method, solver in solvers.items():
            ref = solver.update(wealth)
            require(not solver.failed)
            code = record[method]
            require(
                len(code) == m * m
                and set(code) <= set("01?" if method == "screen" else "01")
            )
            matrix = np.array(list(code)).reshape(m, m)
            mask = matrix == "1"
            unsure = matrix == "?"
            require(not np.diag(mask | unsure).any())
            unfinished += int(unsure.sum())
            mismatch += int(np.sum((mask != ref) & ~unsure))
            lo, hi = rank_intervals(mask)
            inside = int(np.sum(hi <= k))
            if inside == k and first[method] is None:
                first[method] = int(times[index - 1])
            if index == selected["report"]:
                require(np.array_equal(mask, r["masks_row_over_column"][method]))
                require(
                    lo.tolist() == r["ranks"][method]["lo"]
                    and hi.tolist() == r["ranks"][method]["hi"]
                )
                require(
                    selected[method + "_pairs"] == int(mask.sum())
                    and selected[method + "_in"] == inside
                )
                if method == "screen":
                    require(
                        np.array_equal(unsure, r["masks_row_over_column"]["unfinished"])
                        and selected["unfinished"] == int(unsure.sum())
                    )
    require(whole["unfinished"] == unfinished and whole["budget"] == times[-1])
    require(all(whole["first_" + key] == val for key, val in first.items()))
    unresolved = int(getattr(solvers["screen"], "n_unresolved", 0))
    return {
        "status": "inspect" if mismatch + unfinished + unresolved else "match",
        "comparison": "fast-ilp" if fast else "ilp",
        "reports": len(times),
        "directed_decisions_per_method": len(times) * m * (m - 1),
        "mismatches": mismatch,
        "browser_unfinished": unfinished,
        "python_unresolved": unresolved,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--csv", type=Path, help="The same local table in its original row order"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use fast-ilp instead of the slower reference",
    )
    args = parser.parse_args()
    try:
        result = verify(
            json.loads(args.report.read_text(encoding="utf-8")), args.csv, args.fast
        )
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        OSError,
        csv.Error,
        OverflowError,
    ):
        result = {
            "status": "inspect",
            "detail": "Check the full report, CSV, schedule and solver status.",
        }
    print(json.dumps(result))
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
