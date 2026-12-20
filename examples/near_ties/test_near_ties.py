"""Offline tests for the math, sufficient statistics, and rolling adapter."""

import csv
from fractions import Fraction as F
from math import comb
from pathlib import Path

import numpy as np
import pytest
from rankcs_accel import PairwiseWealth

from bound import DEN, SCALE, certify, upper
from finite import close_pair, lower, mass
from race import evidence, run, sample, schedule
from reserve import ReserveMixture, tail_bet
import review

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize(
    "name,n,upper_ppm,lower_ppm",
    [("mmlu", 14042, 22626, 846885), ("hellaswag", 10042, 44924, 989799)],
)
def test_exact_certificates(name, n, upper_ppm, lower_ppm):
    with (HERE / (name + ".csv")).open() as f:
        wins = [list(map(int, line)) for line in csv.reader(f)]
    assert certify(wins)["probability_upper_ppm"] <= upper_ppm
    assert lower(wins, n)["min_correct_ppm"] >= lower_ppm
    wins[5][4] += 1
    with pytest.raises(ValueError):
        certify(wins)


def test_power_rounding():
    for a, b in [(103, 100), (1, 15868), (4095, 4096), (100, 129)]:
        for m in [0, 1, 58, 128, 183, 512, 2519, 4096]:
            u = upper(a, b, m)
            assert u**DEN * b**m >= SCALE**DEN * a**m
            assert (u - 1) ** DEN * b**m <= SCALE**DEN * a**m


@pytest.mark.parametrize("n,a,b", [(40, 1, 9), (71, 10, 9), (99, 8, 1)])
def test_binomial_mass_enclosure(n, a, b):
    w, s, t = mass(n, a, b)
    for k in range(n + 1):
        exact = F(comb(n, k) * a**k * b ** (n - k), (a + b) ** n)
        assert F(w.get(k, 0), t) <= exact <= F(w.get(k, 0) + n, s)


@pytest.mark.parametrize("n,a,b", [(10, 4, 5), (39, 18, 20), (10, 5, 4)])
@pytest.mark.parametrize("slope", [2, 9])
def test_tail_against_exact_trinomial_sum(n, a, b, slope):
    def cut(d):
        return (d + slope - 1) // slope

    p = close_pair(n, a, b, budget=220, cut=cut)
    numer = 0
    for d in range(221):
        m = sum(comb(d, j) * a**j * b ** (d - j) for j in range(cut(d), d + 1))
        numer += comb(220, d) * (n - a - b) ** (220 - d) * m
    exact = F(numer, n**220)
    assert p <= exact and exact - p < F(1, 10**22)


def test_two_way_offline_review():
    t, wins = review.read()
    assert np.array_equal(t, schedule())
    x = evidence(wins)
    for name, path in review.paths(wins):
        np.testing.assert_allclose(x[name], path, atol=1e-9)
        row = run(path, t, np.arange(20, 0, -1))
        assert (
            row["reports"],
            bool(row["returned"]),
            row["history"],
        ) == review.EXPECTED[name]


def test_sample_identical_draws():
    table = np.tile([0.0, 1.0, 0.0, 1.0], (10, 1))
    times = np.array([1, 5, 10, 99])
    w = sample(table, times, np.random.default_rng(0))
    assert np.array_equal(
        w, times[:, None, None] * (table.T @ (1 - table) / len(table))
    )


@pytest.mark.parametrize("mode", ["binary", "bounded"])
def test_exact_prefix_and_batch_equivalence(mode):
    m = 6
    x = np.random.default_rng(805).random((254, m))
    if mode == "binary":
        x = (x > 0.4).astype(float)
    old = PairwiseWealth(m, bet="mixture")
    rolling = ReserveMixture(m)
    batch = ReserveMixture(m)
    # Literal multiplication of all twelve constant accounts.
    st = np.array([0.03, 0.06, 0.12, 0.25, 0.5] + [1 / 2**j for j in range(6, 13)])
    capital = np.ones((m, m, len(st)))
    for block in np.array_split(x, 11):
        for row in block:
            ref = old.update(row)
            out = rolling.update(row)
            capital *= 1 + (row[:, None] - row[None, :])[:, :, None] * st
        prev = capital[:, :, :5].mean(2)
        nxt = (prev + capital[:, :, 5:].mean(2)) / 2
        np.fill_diagonal(nxt, 0)
        np.fill_diagonal(prev, 0)
        np.testing.assert_allclose(np.exp(ref), prev, rtol=1e-11)
        np.testing.assert_allclose(np.exp(out), nxt, rtol=1e-11)
        np.testing.assert_allclose(out, batch.extend(block), atol=1e-11)
        assert np.all(nxt >= prev / 2)


def test_tail_is_predictable_beyond_fixed_prefix():
    cap = 1 / 4096
    assert tail_bet(0, 2**24 - 1) == cap
    assert tail_bet(-100, 2**26 - 1) == cap / 2
    assert tail_bet(2**26, 2**26 - 1) == cap
    assert tail_bet(3 * 2**12, 2**26 - 1) == 3 * cap / 4
    z = ReserveMixture(2)
    # Put the state beyond the deterministic prefix for a local transition.
    z.t = 2**26 - 1
    z._variation[:] = 2**26 - 1
    z.update(np.array([0.0, 1.0]))
    assert z._last[0, 1] == np.log1p(-cap / 2)
    assert z._last[1, 0] == np.log1p(cap / 2)


def test_invalid_input_does_not_modify_state():
    a = ReserveMixture(2)
    for row in [[1, -1], [np.nan, 0.2], [0.2, 0.3, 0.4], [np.inf, 0.2]]:
        with pytest.raises(ValueError):
            a.update(row)
        assert a.t == 0


def test_complete_ilp_crosscheck(tmp_path, capsys):
    from auditresults import audit
    from shutil import copyfile

    for name in ("recorded.csv", "audit-first5.csv", "audit-final95.csv"):
        copyfile(Path(__file__).with_name(name), tmp_path / name)
    audit(tmp_path)
    assert "matching reports and decisions 47004 17861520" in capsys.readouterr().out
    # One changed decision digest in the final order must invalidate the replay.
    path = tmp_path / "audit-final95.csv"
    rows = list(csv.reader(path.read_text().splitlines()))
    col = rows[0].index("history")
    assert rows[-1][col] != "0" * 64
    rows[-1][col] = "0" * 64
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(ValueError, match="disagreement"):
        audit(tmp_path)
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        audit(tmp_path)
