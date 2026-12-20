"""Fixed five-locale decision replay. All raw scores stay local."""

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from rankcs_accel import (
    FastExactCertifier,
    ExactILPCertifier,
    ShortcutCertifier,
    BonferroniCertifier,
    top_k_status,
)
from rankcs_accel import mixture_paths
from panel import load
from shortlist import lift, shortlist, rates, completed_choice


def replay(paths, at, mask, truth, solver_cls, k, retire=True, alpha=0.05):
    n, m = mask.shape
    solver = solver_cls(m, alpha)
    live = np.ones(m, bool)
    frozen = np.full((m, m), -np.inf)
    last = np.full(m, n)
    mistake = failed = done = False
    signature = []
    old = np.zeros(m, dtype=np.int8)
    for t, lw in zip(at, paths):
        keep = live[:, None] & live[None, :]
        frozen[keep] = lw[keep]
        d = solver.update(frozen)
        signature.append(d.copy())
        mistake |= bool((d & ~truth).any())
        if solver.failed:
            failed = True
            break
        status = top_k_status(d, k)
        if np.any((old != 0) & (status != old)):
            raise ValueError("Status retracted")
        old = status
        if retire:
            new = live & (status != 0)
            last[new] = t
            live[new] = False
        if (status != 0).all():
            if not retire:
                last[:] = t
            done = True
            break
    charged = last if done else np.full(m, n)
    judgments = int((mask & (np.arange(n)[:, None] < charged)).sum())
    return dict(
        judgments=judgments,
        cells=int(charged.sum()),
        last=int(charged.max()),
        looks=len(signature),
        failed=int(failed),
        wrong=int(mistake),
        full_fallback=int(not done),
        unresolved=int(getattr(solver, "n_unresolved", 0)),
        ilps=int(getattr(solver, "n_ilp_solves", 0)),
    ), np.array(signature)


def deterministic(uer, mask, group, at, truth, k):
    n, m = mask.shape
    last = np.full(m, n)
    fg = np.zeros((5, m), int)
    unscored = np.stack([mask[group == i].sum(0) for i in range(5)])
    sizes = np.bincount(group)
    before = 0
    live = np.ones(m, bool)
    done = mistake = False

    def rounded(E):
        rates = np.array(
            [[round(int(a) / int(h), 4) for a in r] for h, r in zip(sizes, E)]
        )
        return np.array([round(sum(col.tolist()) / 5, 4) for col in rates.T])

    for ix, t in enumerate(at):
        ms = mask[before:t] & live
        for i in range(5):
            which = group[before:t] == i
            unscored[i] -= ms[which].sum(0)
            fg[i] += np.where(ms[which], uer[before:t][which], 0).sum(0)
        before = t
        d = rounded(fg + unscored)[:, None] < rounded(fg)[None, :]
        mistake |= bool((d & ~truth).any())
        status = top_k_status(d, k)
        new = live & (status != 0)
        last[new] = t
        live[new] = False
        if not live.any():
            done = True
            break
    if mistake:
        raise ValueError("Deterministic contradiction")
    if not done:
        last[:] = n
    return dict(
        judgments=int((mask & (np.arange(n)[:, None] < last)).sum()),
        cells=int(last.sum()),
        last=int(last.max()),
        looks=ix + 1,
        failed=0,
        wrong=0,
        full_fallback=int(not done),
        unresolved=0,
        ilps=0,
    )


def paired(u, group, eligible, seed):
    """Run the on-demand screen and check it independently against batch paths."""
    n, m = u.shape
    seen = np.zeros_like(eligible)

    def judge(i, j):
        if not (eligible[i, j] & ~seen[i, j]).all():
            raise ValueError("repeated or ineligible request")
        seen[i, j] = True
        return u[i, j]

    selected = shortlist(group, eligible, judge, k=3, seed=seed)
    if (
        selected.chosen != completed_choice(u, group, 3)
        or selected.judgments != seen.sum()
    ):
        raise ValueError(f"on-demand selection or accounting error on seed {seed}")

    endpoint = rates(u, group)
    if len(set(endpoint)) != m:
        raise ValueError("expected distinct published UER scores on the pinned panel")
    truth = endpoint[:, None] < endpoint[None, :]
    order = np.random.default_rng(seed).permutation(n)
    mask = eligible[order]
    at = (np.arange(1, 101) * n + 99) // 100
    both = mixture_paths(lift(u[order], group[order]), population_size=n, at=at)
    paths = both[:, :m, m:].copy()
    paths[:, np.arange(m), np.arange(m)] = -np.inf
    methods = dict(
        fast=FastExactCertifier,
        ilp=ExactILPCertifier,
        shortcut=ShortcutCertifier,
        bonf=BonferroniCertifier,
    )
    rows = []
    for k, retire in [(3, True), (3, False), (1, True), (5, True)]:
        names = list(methods) if k == 3 and retire else ["fast", "shortcut"]
        histories = {}
        if seed % 2:
            names.reverse()
        for name in names:
            row, h = replay(paths, at, mask, truth, methods[name], k, retire)
            rows.append(dict(seed=seed, k=k, retire=int(retire), method=name, **row))
            histories[name] = h
            if (
                k == 3
                and retire
                and name == "fast"
                and (row["judgments"], row["cells"], row["looks"])
                != (selected.judgments, selected.cells, selected.reports)
            ):
                raise ValueError(f"query accounting differs on seed {seed}")
        if "ilp" in histories and not all(
            np.array_equal(selected.decisions, h)
            for h in [histories["ilp"], histories["fast"]]
        ):
            raise ValueError(f"exact decision histories differ on seed {seed}")
    rows.append(
        dict(
            seed=seed,
            k=3,
            retire=1,
            method="deterministic",
            **deterministic(u[order], mask, group[order], at, truth, 3),
        )
    )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--orders", type=int, default=1, help="number of recorded orders, from 1 to 100"
    )
    p.add_argument("--out", type=Path, help="optional new aggregate CSV")
    args = p.parse_args()
    if not 1 <= args.orders <= 100:
        p.error("choose 1 through 100 orders")
    if args.out is not None and args.out.exists():
        p.error("use a new file")
    panel = load(sys.stdin.buffer)
    print("Validated 12 providers, 4,270 items and 19,276 eligible judgments.")
    result = []
    for seed in range(2, 2 + args.orders):
        rows = paired(*panel, seed=seed)
        result.extend(rows)
        counts = " ".join(f"{r['method']}={r['judgments']}" for r in rows[:4])
        print(f"seed {seed}   top three   {counts}", flush=True)
    if args.out:
        with args.out.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
    if any(
        r[key]
        for r in result
        for key in ("wrong", "failed", "unresolved", "full_fallback")
    ):
        raise SystemExit(
            "Inspect errors, failures, abstentions or full-table fallbacks."
        )
    print("All exact top-three decisions and query counts agree. All checks passed.")


if __name__ == "__main__":
    main()
