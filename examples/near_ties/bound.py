"""A finite integer check for an infinite-horizon probability bound.

Requires only the Python standard library and a 20 by 20 pair-win matrix.
No optimization or floating point precision is trusted in the inequalities.
"""

from __future__ import annotations
import argparse
import csv
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt
from pathlib import Path

DEN = 128  # allowed wealth powers are multiples of 1/DEN
SCALE = 10**14
BETS = (3, 6, 12, 25, 50)  # percent
MODELS = 20
K = 5
BOUNDARY = (K - 1, K)
# Uniform order threshold: 190 ordered null directions, five components each.
THRESHOLD = MODELS * (MODELS - 1) // 2 * 20 * len(BETS)


@lru_cache(None)
def upper(num, den, m):
    """Integer upper bound on SCALE*(num/den)^(m/DEN)."""
    if num < 1 or den < 1 or m < 0:
        raise ValueError("bad rational power")
    if m == 0:
        return SCALE
    if m == DEN:
        return (SCALE * num + den - 1) // den
    x = (SCALE**DEN * num**m) // (den**m)
    e = DEN
    while e > 1:
        if e % 2:
            raise ValueError("DEN must be a power of two")
        x = isqrt(x)
        e //= 2
    # Repeated integer square roots give the floor of the requested root.
    return x + 1


def safe(a, b, pct, m, base=100):
    # Same-score items contribute a factor of one and cancel out.
    return (
        a * upper(base + pct, base, m) + b * upper(base - pct, base, m)
        <= (a + b) * SCALE
    )


def find_power(a, b, pct, base=100):
    """Choose a positive power whose one-step moment is at most one."""
    # Approximation only proposes an exponent. Verify it with integer bounds.
    lo, hi = 0, 32 * DEN + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        cost = a * (1 + pct / base) ** (mid / DEN) + b * (1 - pct / base) ** (mid / DEN)
        if cost <= a + b:
            lo = mid
        else:
            hi = mid
    if a <= b:
        lo = max(DEN, lo)
    while lo > 0 and not safe(a, b, pct, lo, base):
        lo -= 1
    if not lo:
        raise ValueError("cannot certify negative growth for all components")
    return lo


def orders():
    # Two strict candidate orders differing only at the top-five boundary.
    order = list(range(MODELS))

    def pairs(xs):
        return {(j, k) for a, j in enumerate(xs) for k in xs[:a]}

    union = pairs(order)
    order[K - 1], order[K] = order[K], order[K - 1]
    return sorted(union | pairs(order))


def certify(wins):
    if len(wins) != MODELS or any(len(row) != MODELS for row in wins):
        raise ValueError("bad size")
    if any(type(v) is not int or v < 0 for row in wins for v in row):
        raise ValueError("need nonnegative integer pair counts")
    if any(wins[j][j] for j in range(MODELS)):
        raise ValueError("diagonal must vanish")
    if any(
        wins[i][j] < wins[j][i] for i in range(MODELS) for j in range(i + 1, MODELS)
    ):
        raise ValueError("sort models by nonincreasing mean")
    if wins[K - 1][K] - wins[K][K - 1] != 6:
        raise ValueError("expected a six-item gap")
    offsets = F(0)
    weights = F(0)
    fractional = []
    for j, k in orders():
        a, b = wins[j][k], wins[k][j]
        for pct in BETS:
            m = find_power(a, b, pct)
            if m < DEN:
                fractional.append(m)
            else:
                # Tangency point. Only its positivity is needed.
                h = max(1, round(64 ** (DEN / m)))
                offsets += F((m - DEN) * h, m)
                weights += F(DEN * upper(1, h, m - DEN), m * SCALE)
    residual = int(THRESHOLD - offsets)
    if residual <= 0:
        raise ValueError("invalid tangent budget")
    bound = weights / residual
    for m in fractional:
        bound += F(upper(1, residual, m), SCALE)
    # Round the upper bound up (never to nearest) for display.
    return {
        "terms": len(orders()) * len(BETS),
        "fractional_numerators": fractional,
        "residual": residual,
        "probability_upper_ppm": -(-bound * 10**6 // 1),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "panels",
        nargs="*",
        type=Path,
        default=[
            Path(__file__).with_name(name + ".csv") for name in ["mmlu", "hellaswag"]
        ],
    )
    for path in p.parse_args().panels:
        with path.open(newline="") as f:
            wins = [list(map(int, r)) for r in csv.reader(f)]
        print(path.name, certify(wins))
