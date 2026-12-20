"""Independent integer cross-check, including all pair counts from source."""

import csv
import itertools
import sys
from pathlib import Path
from fractions import Fraction
from math import ceil
from functools import lru_cache
import numpy as np

from bound import certify


def counts(data):
    scores = np.load(data)["scores"].astype(int)
    n, m = scores.shape
    systems = sorted(range(m), key=lambda j: -int(sum(scores[:, j])))[:20]
    sets = [set(np.flatnonzero(scores[:, idx])) for idx in systems]
    return [[len(a - b) for b in sets] for a in sets]


@lru_cache(maxsize=None)
def check_power(x, y, p, q):
    # Propose an upper bound, then raise to the denominator in integers.
    unit = 10**12
    v = ceil(unit * ((x / y) ** (p / q)))
    den = pow(y, p)
    goal = pow(x, p) * pow(unit, q)
    while pow(v, q) * den < goal:
        v += 1
    while pow(v - 1, q) * den >= goal:
        v -= 1
    assert pow(v, q) * den >= goal
    return Fraction(v, unit)


def verify(c):
    orders = [list(range(20)), [0, 1, 2, 3, 5, 4] + list(range(6, 20))]

    def terms(order):
        return {
            (order[j], order[i], k)
            for i, j in itertools.combinations(range(20), 2)
            for k in [3, 6, 12, 25, 50]
        }

    one, two = map(terms, orders)
    assert len(one) == len(two) == 950 and len(one & two) == 945
    H = 950 * 20
    affine = Fraction(0)
    fractional = []
    for j, i, k in one | two:
        a, b = c[j][i], c[i][j]

        def passes(num):
            x = check_power(100 + k, 100, num, 128)
            y = check_power(100 - k, 100, num, 128)
            return a * x + b * y <= a + b

        lo = 0
        hi = 4097
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if passes(mid):
                lo = mid
            else:
                hi = mid
        assert lo and passes(lo)
        r = Fraction(lo, 128)
        if r < 1:
            fractional.append(r)
        else:
            h = max(1, round(64 ** float(1 / r)))
            H -= h * (1 - 1 / r)
            affine += check_power(1, h, lo - 128, 128) / r
    assert H > 0
    H = H.numerator // H.denominator
    bound = affine / H + sum(
        check_power(1, H, p.numerator, p.denominator) for p in fractional
    )
    print("residual", H, "powers", sorted(fractional), "ppm", ceil(10**6 * bound))
    result = certify(c)
    assert result["residual"] == H
    assert result["probability_upper_ppm"] == ceil(10**6 * bound)
    return bound


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for name, pct in [("mmlu", 23), ("hellaswag", 45)]:
        c = counts(Path(sys.argv[1]) / f"{name}.npz")
        assert c == [
            list(map(int, r))
            for r in csv.reader(Path(__file__).with_name(name + ".csv").open())
        ]
        print(name, c[4][5], c[5][4])
        assert verify(c) < Fraction(pct, 1000)
