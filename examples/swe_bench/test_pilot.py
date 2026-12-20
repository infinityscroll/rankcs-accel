"""Synthetic-only checks. No downloads, model calls or external services."""

import itertools
import json

import numpy as np
import pytest
import rcs

import pilot
from pilot import Pilot
from run import bounds, finish, shortlist


def sequence(**opts):
    return rcs.RankConfidenceSequence(9, method="ilp", **opts)


@pytest.mark.parametrize("bet", ["fixed", "mixture", "agrapa", "ons"])
@pytest.mark.parametrize("population", [None, 200])
def test_paired_native_reports_survive_retirement_and_repeat(bet, population):
    a = sequence(bet=bet, population_size=population)
    b = sequence(bet=bet, population_size=population)
    trial = Pilot(a)
    original = a.certifier
    data = np.random.default_rng(7).random((200, 9)) < np.linspace(0.99, 0.01, 9)
    for i, values in enumerate(data, 1):
        for s in (a, b):
            s.observe(np.where(s.active, values, np.nan))
        if i % 40:
            continue
        for _ in range(2):
            ref = b.report()
            r = a.report()
            assert trial.capture(r)
            assert type(r) is rcs.Report and a.certifier is original
            for key in ("dominance", "tier", "lower", "upper", "active"):
                np.testing.assert_array_equal(getattr(r, key), getattr(ref, key))
            assert not ref.failed and not r.failed
        if i == 80:
            for s in (a, b):
                s.retire(0)
                s.retire(8)
    assert a.evaluations == b.evaluations
    before = original._t
    result = trial.replay(fast_first=population is not None)
    assert before == original._t and result["status"] == "match"
    assert result["decisions"] == 9 * 8 * 10
    assert "log_wealth" not in json.dumps(result)
    np.testing.assert_array_equal(a.wealth.log_wealth, b.wealth.log_wealth)


def inspect(p):
    result = p.replay()
    assert result["status"] == "inspect" and "solver_only_ratio" not in result


def test_missing_first_middle_last_or_duplicate_snapshot():
    for miss in [0, 1, 2]:
        s = sequence()
        trial = Pilot(s)
        for i in range(3):
            r = s.update(np.zeros(9))
            if i != miss:
                trial.capture(r)
        inspect(trial)
    s = sequence()
    trial = Pilot(s)
    report = s.update(np.zeros(9))
    assert trial.capture(report)
    assert not trial.capture(report)
    inspect(trial)


def test_stale_report_and_wrong_engine():
    s = sequence()
    trial = Pilot(s)
    report = s.update(np.zeros(9))
    s.observe(np.zeros(9))
    assert not trial.capture(report)
    inspect(trial)
    with pytest.raises(ValueError):
        Pilot(s)
    with pytest.raises(ValueError):
        Pilot(rcs.RankConfidenceSequence(9, method="shortcut"))


def test_memory_failure_and_unresolved_have_no_times():
    s = sequence()
    p = Pilot(s, max_bytes=1)
    assert not p.capture(s.update(np.zeros(9)))
    inspect(p)
    s = sequence()
    p = Pilot(s)
    r = s.update(np.zeros(9))
    s.certifier.n_unresolved += 1
    assert not p.capture(r)
    inspect(p)


@pytest.mark.parametrize("fault", ["abstain", "disagree", "cycle"])
def test_detect_candidate_problem(monkeypatch, fault):
    s = sequence()
    p = Pilot(s)
    assert p.capture(s.update(np.zeros(9)))

    class Bad(pilot.FastExactCertifier):
        def update(self, row):
            d = super().update(row)
            if fault == "abstain":
                self.n_unresolved += 1
            if fault == "disagree":
                d[1, 0] = True
            if fault == "cycle":
                self._d[1, 0] = self._d[0, 1] = True
            return d

    monkeypatch.setattr(pilot, "FastExactCertifier", Bad)
    inspect(p)


def test_integer_bounds_safe_for_all_completions():
    for wins in itertools.product(range(3), repeat=3):
        for remaining in itertools.product(range(2), repeat=3):
            for k in (1, 2):
                state = bounds(np.array(wins), np.array(remaining), k)
                for more in itertools.product(*(range(q + 1) for q in remaining)):
                    totals = np.add(wins, more)
                    for j, v in enumerate(state):
                        if v == 1:
                            assert np.sum(totals >= totals[j]) <= k
                        if v == -1:
                            assert np.sum(totals > totals[j]) >= k


@pytest.mark.parametrize("method", ["bounds", "shortcut", "ilp", "fast-ilp"])
def test_shortlist_fetches_only_unsettled_and_keeps_ties(method):
    def evaluate(tied):
        x = np.zeros((150, 4))
        x[:, 0] = 1
        if tied:
            x[:, 1] = 1
        seen = np.zeros_like(x, bool)

        def fetch(rows, cols):
            at = np.ix_(rows, cols)
            assert not seen[at].any()
            seen[at] = True
            return x[at]

        got, *_ = shortlist(150, 4, 1, fetch, order=np.arange(150), method=method)
        assert got == finish(np.zeros(4), x.sum(0), 1)
        return got, seen

    got, seen = evaluate(False)
    assert got == [0] and not seen.all()
    got, seen = evaluate(True)
    assert got is None and seen[:, :2].all()


def test_input_contract():
    for order in [[1, 1], [0, -1], [0, 2], [0.0, 1.0], [0]]:
        with pytest.raises(ValueError):
            shortlist(2, 3, 1, lambda r, c: None, order=order, method="bounds")
    for bad in [np.ones((2, 4)), np.full((2, 3), np.nan), np.full((2, 3), 0.01)]:
        with pytest.raises(ValueError):
            shortlist(
                2, 3, 1, lambda r, c, value=bad: value, order=[0, 1], method="bounds"
            )
