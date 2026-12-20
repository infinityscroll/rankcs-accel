"""Retire settled models for a finite binary top-k screen. No scores are fetched twice."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rankcs_accel
import rcs

from pilot import Pilot
from table import PIN, panel


def bounds(wins, remaining, k):
    """A safe baseline from [wins, wins + remaining] integer score intervals."""
    low = wins
    high = wins + remaining
    inside = (high[:, None] >= low[None, :]).sum(0) <= k  # includes itself
    outside = (low[:, None] > high[None, :]).sum(0) >= k
    return inside.astype(int) - outside.astype(int)


def finish(state, wins, k):
    """Unsettled models have all their scores when this is called."""
    chosen = np.flatnonzero(state > 0)
    open_ids = np.flatnonzero(state == 0)
    left = k - len(chosen)
    if left < 0 or left > len(open_ids):
        raise ValueError("Inconsistent membership")
    ids = open_ids[np.argsort(-wins[open_ids], kind="stable")]
    if 0 < left < len(ids) and wins[ids[left - 1]] == wins[ids[left]]:
        return None  # no unique shortlist
    return sorted(int(i) for i in np.r_[chosen, ids[:left]])


def shortlist(n, m, k, fetch, *, order, method, every=10, pilot=False):
    """fetch(rows, cols) returns the binary matrix for just those tasks and systems.

    The order is a prespecified uniform permutation. Only the caller sees the full
    replay table. Count or compute the excluded cells separately if the ranking fails.
    """
    if (
        method not in {"bounds", "ilp", "fast-ilp", "shortcut"}
        or pilot
        and method != "ilp"
    ):
        raise ValueError("Unsupported method or pilot target")
    order = np.asarray(order)
    if (
        not 0 < k < m
        or n < 1
        or every < 1
        or order.shape != (n,)
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), np.arange(n))
    ):
        raise ValueError("Invalid design")
    pkg = rankcs_accel if method == "fast-ilp" else rcs
    seq = (
        None
        if method == "bounds"
        else pkg.RankConfidenceSequence(m, method=method, population_size=n, alpha=0.05)
    )
    trial = Pilot(seq) if pilot else None
    state = np.zeros(m, dtype=int)
    wins = np.zeros(m, dtype=np.int64)
    remaining = np.full(m, n, dtype=np.int64)
    trace = hashlib.sha256()
    reports = 0
    started = perf_counter()
    for start in range(0, n, every):
        rows = order[start : start + every]
        cols = np.flatnonzero(state == 0)
        values = np.asarray(fetch(rows.copy(), cols.copy()))
        if (
            values.shape != (len(rows), len(cols))
            or not ((values == 0) | (values == 1)).all()
        ):
            raise ValueError("A complete binary result per requested cell is required")
        wins[cols] += values.sum(0).astype(np.int64)
        remaining[cols] -= len(rows)
        reports += 1
        signal = bounds(wins, remaining, k)
        if seq is not None:
            partial = np.full(m, np.nan)
            for row in values:
                partial.fill(np.nan)
                partial[cols] = row
                seq.observe(partial)
            report = seq.report()
            if trial is not None:
                trial.capture(report)
            if report.failed or getattr(seq.certifier, "n_unresolved", 0):
                raise RuntimeError(
                    "Failed or unresolved comparison. Complete the table instead."
                )
            status = report.top_k(k)
            if ((signal * status) < 0).any():
                raise RuntimeError("Conflicting decisions. Complete the table instead.")
            signal = np.where(status == 0, signal, status)
            trace.update(np.packbits(report.dominance).tobytes())
        if (signal * state < 0).any():
            raise RuntimeError("Conflicting decisions. Complete the table instead.")
        now = (state == 0) & (signal != 0)
        state[now] = signal[now]
        trace.update(state.astype(np.int8).tobytes())
        if seq is not None:
            for j in np.flatnonzero(now):
                seq.retire(int(j))
        if (state == 1).sum() >= k or (state == -1).sum() >= m - k:
            break
    result = finish(state, wins, k)
    elapsed = perf_counter() - started
    return result, reports, trace.hexdigest(), elapsed, trial


def one(x, calls, cost, seed, method, k=3, every=10, pilot=False):
    n, m = x.shape
    order = np.random.default_rng(seed).permutation(n)
    requested = np.zeros_like(x, dtype=bool)

    def fetch(rows, cols):
        ix = np.ix_(rows, cols)
        if requested[ix].any():
            raise AssertionError("Repeated request")
        requested[ix] = True
        return x[ix]

    got, reports, trace, elapsed, trial = shortlist(
        n, m, k, fetch, order=order, method=method, every=every, pilot=pilot
    )
    true = finish(np.zeros(m, dtype=int), x.sum(0), k)
    audit = {
        "seed": seed,
        "method": method,
        "k": k,
        "every": every,
        "reports": reports,
        "unique": got is not None,
        "correct": got == true,
        "cells": int(requested.sum()),
        "calls": int(calls[requested].sum()),
        "cost": float(cost[requested].sum()),
        "elapsed_seconds": elapsed,
        "trace": trace,
        "mask": hashlib.sha256(np.packbits(requested).tobytes()).hexdigest(),
    }
    if trial is not None:
        audit["pilot"] = trial.replay(fast_first=bool(seed % 2))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--first", type=int, default=2)
    parser.add_argument("--orders", type=int, default=1)
    parser.add_argument(
        "--pilot", action="store_true", help="also record and replay stock ILP reports"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.orders < 1 or args.first < 0:
        parser.error("Specify positive orders and a nonnegative first seed.")
    x, calls, cost = panel(args.data)
    print(
        json.dumps(
            {
                "revision": PIN,
                "cells": x.size,
                "calls": int(calls.sum()),
                "cost": float(cost.sum()),
            }
        )
    )
    out = args.output.open("x") if args.output else None
    try:
        for seed in range(args.first, args.first + args.orders):
            methods = ["bounds", "shortcut", "ilp", "fast-ilp"]
            if seed % 2:
                methods.reverse()
            for method in methods:
                record = one(
                    x, calls, cost, seed, method, pilot=args.pilot and method == "ilp"
                )
                text = json.dumps(record, allow_nan=False)
                print(text, flush=True)
                if out:
                    print(text, file=out, flush=True)
    finally:
        if out:
            out.close()


if __name__ == "__main__":
    main()
