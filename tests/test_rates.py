"""Numerical checks of the analytic rate examples and threshold comparison."""

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad

from rankcs_accel.rates import GRID, iid, integral, onset, bottleneck, finite_bound, miss


def test_bad_direct_good_path():
    p = [0.5055, 0.4945]
    direct = max(iid([1.0, -1.0], p, b) for b in GRID)
    edge = max(iid([0.5, -0.5], p, b) for b in GRID)
    assert direct == pytest.approx(-0.00012010356808768)
    assert edge == pytest.approx(0.00005249971852213)
    g = [[0, edge, 0], [0, 0, edge], [0, 0, 0]]
    assert bottleneck(g)[0, 2] == edge


def test_binary_no_first_order_gain():
    # General co-occurrence, including correlated binary columns and ties.
    x = np.asarray(list(product([0, 1], repeat=4)))
    diff = x[:, :, None] - x[:, None, :]
    rng = np.random.default_rng(4503134)
    for _ in range(60):
        p = rng.dirichlet(np.full(len(x), 0.9))
        g = np.maximum(0, np.max([np.einsum("i,ijk->jk", p, np.log1p(b * diff)) for b in GRID], axis=0))
        np.testing.assert_allclose(bottleneck(g), g, rtol=0, atol=1e-14)


def test_bottleneck_with_remote_cycle():
    a = np.zeros((5, 5))
    a[1, 2] = 0.8
    a[2, 1] = 0.4
    a[3, 4] = 0.7
    assert bottleneck(a)[4, 0] == 0.4
    assert bottleneck(a)[3, 4] == 0.7


@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_power_sandwich_mixed_histories(m):
    from rankcs_accel import true_pair_masks

    rng = np.random.default_rng(450086 + m)
    x = true_pair_masks(m).astype(float)
    n = m * (m - 1)
    for _ in range(16):
        wealth = rng.exponential(3.0, (7, m, m)) ** 3
        g = (x.reshape(len(x), -1) @ wealth.reshape(len(wealth), -1).T).max(1) / x.sum((1, 2))
        exact = np.where(x, g[:, None, None], np.inf).min(axis=0)
        np.fill_diagonal(exact, 0.0)
        b = bottleneck(wealth.max(axis=0))
        assert np.all(b / n <= exact + 1.0e-10)
        assert np.all(b >= exact - 1.0e-10)


def test_finite_phase():
    z = [1.0, -1.0]
    assert np.isinf(onset(z, [0.50005, 0.49995]))
    assert onset(z, [0.505, 0.495]) == pytest.approx(0.58687048205, abs=5.0e-10)
    pw = [0.55, 0.45]
    assert onset(z, pw) == 0.0
    f = onset(z, pw, 0.08)
    assert 0 < f < 1
    assert max(integral(z, pw, b, f) for b in GRID) == pytest.approx(0.08)
    # A tiny rounded difference must not raise a math domain error.
    assert np.isfinite(integral([1e-18], [1], 0.25))


@pytest.mark.parametrize("bet", [0.03, 0.5])
@pytest.mark.parametrize("delta", [0.01, 0.35, 1.0])
def test_integral_against_quadrature(bet, delta):
    z = np.asarray([-1.0, -0.3, 0.0, 1.0])
    for p in [
        [1, 0, 0, 0],
        [0.5, 0, 0, 0.5],
        [0.38, 0.22, 0.15, 0.25],
        [0.1, 0.2, 0.15, 0.55],
        [0.495, 0, 0, 0.505],
        [0, 0, 0, 1],
    ]:
        gap = float(z @ p)
        kink = (1 - delta) / (1 - delta + gap) if gap > 0 else 1 / (1 - gap)

        def h(u):
            b = np.clip(-gap * u / (1 - u), -1 + delta, 1.0)
            return np.log1p(bet * (z - b) / (1 + b)) @ p

        for t in (0.3, 0.99, 1.0):
            direct = quad(h, 0, t, points=[kink] if 0 < kink < t else [], epsabs=1e-12, epsrel=1e-12)[0]
            assert integral(z, p, bet, t, delta) == pytest.approx(direct, abs=5e-11)


def test_finite_constant_and_prefix():
    a, v = finite_bound([1.0], [900], 0.5, 600)
    assert v == 0 and a > 100
    assert miss([1.0], [900], 9, 600) == 0.001
    assert miss([-1.0], [900], 9, 600) == 1.0
    z, counts = [-1, 0, 1], [125, 270, 605]
    for t in (1, 200, 990, 1000):
        lo, v1 = finite_bound(z, counts, 0.12, t, lower=True)
        hi, v2 = finite_bound(z, counts, 0.12, t, lower=False)
        assert lo <= hi and min(v1, v2) >= 0
    assert 0 <= miss(z, counts, 20, 800) < 0.01


def test_input_validation():
    with pytest.raises(ValueError):
        integral([2], [1], 0.25)
    with pytest.raises(ValueError):
        integral([0.5], [0], 0.25)
    with pytest.raises(ValueError):
        finite_bound([0.25], [2], 0.25, 3)
    with pytest.raises(ValueError):
        bottleneck([[float("nan")]])
    with pytest.raises(ValueError):
        onset([1], [1], -1)
