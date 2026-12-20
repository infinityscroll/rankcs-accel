"""Synthetic, offline checks of the live adapter and the released aggregate records."""

from pathlib import Path
import numpy as np
import pytest
from rankcs_accel import ExactILPCertifier, FastExactCertifier, mixture_paths
from replay import replay
from shortlist import completed_choice, lift, rates, shortlist
from summarize import audit


def test_committed_data():
    data = audit(Path(__file__).with_name("records.csv"))
    e = data[3, 1, "fast"]
    assert sum(d["judgments"] for d in e.values()) == 346703
    assert sum(d["looks"] for d in e.values()) == 4482


@pytest.mark.parametrize("seed", [3, 19, 32])
def test_live_vs_reference(seed):
    rng = np.random.default_rng(123)
    g = np.repeat([0, 1, 2], [103, 130, 246])
    n, m = len(g), 5
    u = rng.random((n, m)) < [0.01, 0.04, 0.45, 0.75, 0.89]
    mask = u | (rng.random(u.shape) < 0.23)
    # The cheaper test may know which cells can be nonzero, not their labels.
    asked = np.zeros_like(mask)

    def judge(i, j):
        assert (mask[i, j] & ~asked[i, j]).all()
        asked[i, j] = True
        return u[i, j]

    res = shortlist(g, mask, judge, k=2, seed=seed, looks=21)
    assert res.chosen == (0, 1) == completed_choice(u, g, 2)
    assert not res.fallback and not res.failed
    assert asked.sum() == res.judgments < mask.sum()
    order = np.random.default_rng(seed).permutation(n)
    at = (np.arange(1, 22) * n + 20) // 21
    paths = mixture_paths(lift(u, g)[order], population_size=n, at=at)[:, :m, m:].copy()
    paths[:, np.arange(m), np.arange(m)] = -np.inf
    r = rates(u, g)
    assert np.array_equal(r[:, None] < r[None, :], np.triu(np.ones((m, m), bool), 1))
    record, history = replay(
        paths, at, mask[order], r[:, None] < r[None, :], ExactILPCertifier, 2
    )
    assert res.judgments == record["judgments"]
    assert res.cells == record["cells"]
    assert np.array_equal(history, res.decisions)


def test_unbalanced_groups():
    g = np.array([0] * 3 + [1] * 100)
    u = np.zeros((103, 2))
    u[0, 0] = 1
    u[3:13, 1] = 1
    # Macro and pooled errors put different providers first.
    assert np.argmin(u.mean(axis=0)) == 0
    assert completed_choice(u, g, 1) == (1,)
    assert rates(u, g).tolist() == [round(0.3333 / 2, 4), 0.05]
    x = lift(u, g)
    assert np.all((x >= 0) & (x <= 1))
    assert (x[:, 1] - x[:, 2]).mean() > 0


def test_all_zero_tie():
    result = shortlist(
        [0, 0, 0],
        np.zeros((3, 2), bool),
        lambda i, j: pytest.fail("no calls expected"),
        k=1,
    )
    assert result.fallback and result.chosen is None and result.judgments == 0


@pytest.mark.parametrize("problem", ["failed", "unresolved"])
def test_fallback(problem):
    class Bad:
        def __init__(self, m, alpha):
            self.failed = problem == "failed"
            self.n_unresolved = int(problem == "unresolved")
            self.m = m

        def update(self, e):
            return np.zeros((self.m, self.m), bool)

    u = np.tile([1, 0, 0, 1], (100, 1))
    eligible = np.ones_like(u, bool)
    seen = np.zeros_like(eligible)

    def judge(i, j):
        assert not seen[i, j].any()
        seen[i, j] = True
        return u[i, j]

    s = shortlist([0] * 100, eligible, judge, k=2, seed=9, certifier=Bad)
    assert s.fallback and s.reports == 1 and s.chosen == (1, 2)
    assert seen.all() and s.judgments == 400


@pytest.mark.parametrize("label", [[-1, 1], [0.3, 1], [0], [None, 0], [1, np.nan]])
def test_bad_answers(label):
    with pytest.raises(ValueError):
        shortlist([0], np.array([[True, True]]), lambda i, j: label, k=1)


@pytest.mark.parametrize(
    "g,a,k",
    [
        ([0], [[0, 1]], 1),
        ([-1], [[True, True]], 1),
        ([1], [[True, True]], 1),
        ([0], [[True, True]], 2),
        ([0], [[True, True]], 0),
        ([0], [[True]], 1),
    ],
)
def test_bad_design(g, a, k):
    with pytest.raises(ValueError):
        shortlist(
            g,
            a,
            lambda i, j: pytest.fail("should reject before calling"),
            k=k,
            certifier=FastExactCertifier,
        )
