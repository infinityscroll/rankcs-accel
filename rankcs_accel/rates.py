"""Finite and asymptotic power calculations for paired score differences."""

from __future__ import annotations

import math
import numpy as np

GRID = (0.03, 0.06, 0.12, 0.25, 0.50)


def _law(z, p):
    z = np.asarray(z, dtype=float)
    p = np.asarray(p, dtype=float)
    if z.ndim != 1 or p.shape != z.shape or not len(p) or not np.all((-1 <= z) & (z <= 1)):
        raise ValueError("z must be a vector of differences in [-1,1]")
    if not np.all(p >= 0) or not math.isclose(float(p.sum()), 1.0, abs_tol=1e-12):
        raise ValueError("invalid mass vector")
    return z, p / p.sum()


def _params(bet, delta):
    if not 0 < bet < 1 or not 0 < delta <= 1 or delta - 1.0 == -1.0:
        raise ValueError("invalid bet or clip")


def iid(z, p, bet):
    _params(bet, 1)
    z, p = _law(z, p)
    return float(np.log1p(bet * z) @ p)


def _primitive(a, t):
    x = 1 - a * t
    if abs(a * t) < 1e-5:
        return -sum((a * t) ** k * t / (k * (k + 1)) for k in range(1, 5))
    if x <= 0.0:  # A near-zero gap can round the clip endpoint to 1.
        return -t
    return -t - x * math.log1p(-a * t) / a


def integral(z, p, bet, fraction=1.0, delta=0.01):
    """Integral from 0 to fraction of the limiting finite log-growth curve."""
    z, p = _law(z, p)
    _params(bet, delta)
    if not 0 <= fraction <= 1:
        raise ValueError("bad fraction")
    gap = float(z @ p)
    if gap == 0:
        return fraction * iid(z, p, bet)
    stop = (1 - delta) / (1 - delta + gap) if gap > 0 else 1 / (1 - gap)
    t = min(stop, fraction)
    clip = -1 + delta if gap > 0 else 1.0
    out = 0.0
    for a, w in zip(z, p):
        if a == -1:
            out += w * fraction * math.log1p(-bet)
            continue
        v = 1 + bet * a
        # Until the clip h=log v+log(1-r*u)-log(1-(1+gap)*u).
        r = 1 + (1 - bet) * gap / v
        part = t * math.log(v) + _primitive(r, t) - _primitive(1 + gap, t)
        tail = (fraction - t) * math.log1p(bet * (a - clip) / (1 + clip))
        out += w * (part + tail)
    return float(out)


def onset(z, p, threshold=0.0, grid=GRID, delta=0.01):
    """Infimum fraction where a component integral strictly exceeds a threshold."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be nonnegative")

    def rate(t):
        return max(integral(z, p, b, t, delta) for b in grid)

    if rate(1.0) <= threshold:
        return math.inf
    if threshold == 0 and max(iid(z, p, b) for b in grid) > 0:
        return 0.0
    a, b = 0.0, 1.0
    for _ in range(52):
        m = (a + b) / 2
        if rate(m) > threshold:
            b = m
        else:
            a = m
    return b


def bottleneck(arc):
    """Strongest directed path to every target or any cycle anywhere."""
    out = np.array(arc, dtype=float)
    if out.ndim != 2 or out.shape[0] != out.shape[1] or not np.all(out >= 0):
        raise ValueError("need a square matrix of nonnegative weights")
    np.fill_diagonal(out, 0.0)
    for k in range(len(out)):
        np.maximum(out, np.minimum(out[:, k, None], out[None, k, :]), out=out)
    cycle = np.diag(out).max()
    out = np.maximum(out, cycle)
    np.fill_diagonal(out, 0.0)
    return out


def finite_bound(z, counts, bet, t, eta=0.001, delta=0.01, lower=True):
    """The deterministic A and V in (F1), for a fixed population histogram."""
    _params(bet, delta)
    counts = np.asarray(counts)
    if counts.ndim != 1 or counts.dtype.kind not in "iu" or np.any(counts <= 0):
        raise ValueError("positive integer frequencies required")
    n = int(counts.sum())
    if not isinstance(t, (int, np.integer)) or t < 1 or t > n or not 0 < eta < 1:
        raise ValueError("invalid look or tail allocation")
    z, p = _law(z, counts / n)
    gap = float(z @ p)
    r = n - np.arange(t, dtype=float)
    a = np.sqrt(2 * np.minimum(n - r, r) * math.log(2 * n / eta))
    b = np.clip((-(n - r) * gap + (a if lower else -a)) / r, -1 + delta, 1.0)
    h = np.log1p(bet * (z[:, None] - b) / (1 + b))
    later = np.cumsum(h[:, ::-1], axis=1)[:, ::-1] - h
    d = h - later / np.maximum(1, r - 1)
    v = np.square(np.ptp(d, axis=0)).sum()
    return float(p @ h.sum(axis=1)), float(v)


def miss(z, counts, m, t, alpha=0.05, grid=GRID, eta=0.001, delta=0.01):
    """Oracle upper bound on a pair's failure to cross by look t."""
    if m < 2 or not 0 < alpha < 1:
        raise ValueError("model count or level")
    target = math.log(len(grid) * m * (m - 1) / alpha)
    result = 1.0
    for bet in grid:
        a, v = finite_bound(z, counts, bet, t, eta, delta)
        if a > target:
            result = min(result, eta + (math.exp(-2 * (a - target) ** 2 / v) if v > 0 else 0.0))
    return result
