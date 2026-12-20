"""Integer lower probability bound for resolving the top five at ten million.

Run next to the pair counts. Uses the standard library only.
"""

import csv
from fractions import Fraction as F
from math import factorial, ceil
from pathlib import Path

from bound import (
    BETS,
    DEN,
    MODELS,
    SCALE,
    THRESHOLD as DEFAULT_THRESHOLD,
    certify,
    find_power,
    upper,
)

UNIT = 1 << 112
T = 10**7
THRESHOLD = 106400  # 20*19*20*14
N = {"mmlu": 14042, "hellaswag": 10042}


def exp_lower(x, degree=48):
    """Positive Taylor partial sum for exp(x) at rational x >= 0."""
    if x < 0:
        raise ValueError("expected nonnegative input")
    return sum(x**i / factorial(i) for i in range(degree + 1))


def mass(n, a, b):
    """Mode-relative lower bounds on unnormalized Bin(n, a/(a+b)) masses."""
    if n < 1 or a < 1 or b < 1:
        raise ValueError("positive n and both outcomes required")
    mode = (n + 1) * a // (a + b)
    values = {mode: UNIT}
    w = UNIT
    for j in range(mode, 0, -1):
        w = w * j * b // ((n + 1 - j) * a)
        if not w:
            break
        values[j - 1] = w
    w = UNIT
    for j in range(mode, n):
        w = w * (n - j) * a // ((j + 1) * b)
        if not w:
            break
        values[j + 1] = w
    # Each ratio away from the mode is at most one. At most n floor
    # operations can each lose less than one unit, even beyond the cutoff.
    low = sum(values.values())
    return values, low, low + n * (n + 1)


def ceiling(x, y):
    return -(-x // y)


def target():
    """A conservative integer win threshold for the 1/128 component."""
    v = F(1, 128)
    gain = v - v**2 / 2 + v**3 / 3 - v**4 / 4
    loss = v + v**2 / 2 + v**3 / 3 + v**4 / (4 * (1 - v))
    c = F(11575, 1000)
    if exp_lower(c) <= THRESHOLD:
        raise ValueError("bad log threshold")
    scale = 10**14
    A, B, C = int(scale * gain), ceil(scale * loss), ceil(scale * c)
    return lambda d: ceiling(B * d + C, A + B)


def close_pair(n, a, b, *, budget=T, cut=None):
    """Lower-bound the chance of a large enough account at the final look."""
    if cut is None:
        cut = target()
    w, _, total = mass(budget, a + b, n - a - b)
    d0 = min(w)
    h = cut(d0)
    if not 0 < h < d0:
        raise ValueError("threshold outside central support")
    f, lo, hi = mass(d0, a, b)
    pm = f.get(h, 0)
    # A lower and an upper bound on P(W_d = h) times UNIT.
    pl = pm * UNIT // hi
    pu = ceiling((pm + d0) * UNIT, lo)
    # Lower bound on P(W_d >= h) in the same units.
    q = sum(p for i, p in f.items() if i >= h) * UNIT // hi
    s = w[d0] * max(q, 0)
    for d in range(d0 + 1, max(w) + 1):
        next_h = cut(d)
        if next_h == h:
            numerator, denominator = b * d, (a + b) * (d - h)
            pl = pl * numerator // denominator
            pu = ceiling(pu * numerator, denominator)
            q += pl * h // d
        elif next_h == h + 1:
            q -= ceiling(pu * b, a + b)
            h += 1
            numerator, denominator = a * d, (a + b) * h
            pl = pl * numerator // denominator
            pu = ceiling(pu * numerator, denominator)
        else:
            raise ValueError("unexpected win-threshold increment")
        s += w[d] * max(q, 0)
    return F(s, total * UNIT)


def loss_bound(n, a, b):
    # E[(1+Z/128)^(-1)] = 1 - (a/129 - b/127)/n.
    x = T * (F(a, 129) - F(b, 127)) / n
    if x >= 40:
        # Markov, (1-u)^T <= exp(-Tu), positive Taylor partial sum.
        return min(F(1), F(THRESHOLD) / exp_lower(x))
    return 1 - close_pair(n, a, b)


def expanded_failure(wins):
    """Upper bound on the chance of rejecting a fixed strict refinement."""
    certify(wins)  # validate counts and orientation
    offsets = F(0)
    weights = F(0)
    bets = [(pct, 100, 10) for pct in BETS] + [(1, 1 << j, 14) for j in range(6, 13)]
    for j in range(MODELS):
        for k in range(j):
            for num, den, inv_weight in bets:
                m = find_power(wins[j][k], wins[k][j], num, den)
                if m < DEN:
                    raise ValueError("a null should admit power one")
                h = max(1, round(64 ** (DEN / m)))
                offsets += F((m - DEN) * h, m * inv_weight)
                weights += F(DEN * upper(1, h, m - DEN), m * SCALE * inv_weight)
    cash = F(DEFAULT_THRESHOLD, len(BETS)) - offsets
    if cash <= 0:
        raise ValueError("insufficient threshold")
    return min(F(1, 20), weights / cash)


def lower(wins, n):
    """Union bound over all 75 cross-cut comparisons and a true order."""
    miss = F(0)
    for j in range(5):
        for k in range(5, 20):
            a, b = wins[j][k], wins[k][j]
            if not a > b >= 0 or a + b > n:
                raise ValueError("invalid cross-boundary counts")
            miss += loss_bound(n, a, b)
    order = expanded_failure(wins)
    return dict(
        max_refinement_rejected_ppm=ceil(10**6 * order),
        max_missing_pair_ppm=ceil(10**6 * miss),
        min_correct_ppm=int(10**6 * (1 - order - miss)),
    )


if __name__ == "__main__":
    for name, n in N.items():
        with Path(__file__).with_name(name + ".csv").open(newline="") as f:
            table = [list(map(int, line)) for line in csv.reader(f)]
        print(name, lower(table, n))
