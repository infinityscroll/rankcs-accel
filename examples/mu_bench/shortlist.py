"""Fixed-table, macro-averaged error screening with a batched judgment callback.

Only eligible cells need a verdict. Every other verdict must be known to be zero.
The callback receives two equally sized integer arrays of row and provider IDs.
See README.md for the target, rounding rule, required assumptions and limits.
"""

from dataclasses import dataclass
import numpy as np
from rankcs_accel import FastExactCertifier, PairwiseWealth, top_k_status

ROUND_GUARD = 0.00020001


@dataclass
class Selection:
    # None means that a tie spans the cutoff on the completed table.
    chosen: tuple[int, ...] | None
    judgments: int
    cells: int
    reports: int
    fallback: bool
    failed: bool
    unresolved: int
    decisions: np.ndarray


def validate_design(group, eligible, k, looks, alpha):
    a = np.asarray(eligible)
    g = np.asarray(group)
    if a.ndim != 2 or not a.size or a.dtype.kind != "b":
        raise ValueError("expected a nonempty, boolean item by provider mask")
    n, m = a.shape
    if (
        g.shape != (n,)
        or g.dtype.kind not in "iu"
        or not np.array_equal(np.unique(g), np.arange(len(np.unique(g))))
    ):
        raise ValueError("use contiguous integer groups starting at zero")
    if type(k) is not int or not 1 <= k < m:
        raise ValueError("k must be between one and the provider count minus one")
    if type(looks) is not int or looks < 1:
        raise ValueError("looks must be positive")
    if not 0 < alpha < 1 or not np.isfinite(m**2 / alpha):
        raise ValueError("invalid alpha")
    return g.astype(int), a.copy()


def rates(errors, group):
    """Reproduce Python's four-place rounding inside and after the macro mean."""
    count = np.bincount(group)
    by_group = [np.sum(errors[group == g], axis=0) for g in range(len(count))]
    return np.array(
        [
            round(
                sum(round(int(x) / int(n), 4) for x, n in zip(row, count)) / len(count),
                4,
            )
            for row in zip(*by_group)
        ]
    )


def completed_choice(errors, group, k):
    r = rates(errors, group)
    ix = np.argsort(r)
    if r[ix[k - 1]] == r[ix[k]]:
        return None
    return tuple(int(i) for i in sorted(ix[:k]))


def offsets(group):
    counts = np.bincount(group)
    scale = counts.min() / counts[group]
    gap = ROUND_GUARD * len(counts) * counts.min() / len(group)
    return scale, gap


def lift(errors, group):
    """Columns 0:m versus m:2m encode the rounded macro-mean comparison."""
    scale, gap = offsets(group)
    x = (1 - errors) * scale[:, None]
    return np.c_[x / (1 + gap), (x + gap) / (1 + gap)]


class Judgments:
    """Store only revealed labels, with all ineligible entries fixed at zero."""

    def __init__(self, eligible, judge):
        self.left = eligible.copy()
        self.errors = np.zeros_like(eligible, dtype=np.int8)
        self.judge = judge
        self.count = 0

    def request(self, i, j):
        if not len(i):
            return
        if not self.left[i, j].all() or len(
            np.unique(i * self.left.shape[1] + j)
        ) != len(i):
            raise RuntimeError("duplicate or ineligible judgment")
        values = np.asarray(self.judge(i.copy(), j.copy()))
        if (
            values.shape != i.shape
            or values.dtype.kind not in "biuf"
            or not np.isin(values, (0, 1)).all()
        ):
            raise ValueError("return one binary verdict per requested pair, in order")
        self.errors[i, j] = values
        self.left[i, j] = False
        self.count += len(i)

    def finish(self, group, k):
        self.request(*np.nonzero(self.left))
        return completed_choice(self.errors, group, k)


def shortlist(
    group,
    eligible,
    judge,
    *,
    k=3,
    seed=None,
    looks=100,
    alpha=0.05,
    certifier=FastExactCertifier,
):
    """Draw one uniform permutation, ask for live cells and freeze retired pairs.

    Use a fresh independent seed and fix the design before starting a real run.
    If the set fails, a comparison abstains, or the cutoff stays unsettled, request
    every remaining eligible cell and report the direct result (or a cutoff tie).
    """
    group, eligible = validate_design(group, eligible, k, looks, alpha)
    n, m = eligible.shape
    scale, gap = offsets(group)
    order = np.random.default_rng(seed).permutation(n)
    looks = min(looks, n)
    observer = PairwiseWealth(2 * m, population_size=n, bet="mixture")
    solver = certifier(m, alpha)
    verdicts = Judgments(eligible, judge)
    live = np.ones(m, bool)
    sequence = []
    before = cells = 0
    for t in (np.arange(1, looks + 1) * n + looks - 1) // looks:
        batch = order[before:t]
        i, j = np.nonzero(eligible[batch] & live)
        verdicts.request(batch[i], j)
        cells += len(batch) * int(live.sum())
        for row in batch:
            x = np.full(m, np.nan)
            x[live] = (1 - verdicts.errors[row, live]) * scale[row]
            observer.update(np.concatenate((x / (1 + gap), (x + gap) / (1 + gap))))
        before = t
        # Both copies of a retired provider stop participating from now on.
        evidence = observer.log_wealth[:m, m:].copy()
        np.fill_diagonal(evidence, -np.inf)
        d = solver.update(evidence)
        sequence.append(d.copy())
        unresolved = int(getattr(solver, "n_unresolved", 0))
        if solver.failed or unresolved:
            break
        status = top_k_status(d, k)
        for provider in np.flatnonzero(live & (status != 0)):
            live[provider] = False
            observer.retire(provider)
            observer.retire(m + provider)
        if not live.any():
            chosen = tuple(int(j) for j in np.flatnonzero(status == 1))
            if len(chosen) != k:
                break
            return Selection(
                chosen,
                verdicts.count,
                cells,
                len(sequence),
                False,
                False,
                0,
                np.asarray(sequence),
            )
    chosen = verdicts.finish(group, k)
    return Selection(
        chosen,
        verdicts.count,
        n * m,
        len(sequence),
        True,
        bool(solver.failed),
        unresolved,
        np.asarray(sequence),
    )
