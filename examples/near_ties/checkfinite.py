"""Independent direct summation for diagnostic agreement with the rational bounds."""

from finite import N, T, close_pair, lower, target
from pathlib import Path
import numpy as np
from scipy.stats import binom


def direct(n, a, b):
    center = T * (a + b) / n
    d = np.arange(max(0, int(center - 30000)), min(T, int(center + 30000)))
    raw = np.ceil(
        (np.log(106400) - d * np.log1p(-1 / 128))
        / (np.log1p(1 / 128) - np.log1p(-1 / 128))
    ).astype(int)
    cuts = np.array([target_fun(int(v)) for v in d])
    assert np.all(cuts >= raw)
    probs = binom.pmf(d, T, (a + b) / n)
    v = np.dot(probs, binom.sf(cuts - 1, d, a / (a + b)))
    v2 = np.dot(probs, binom.sf(raw - 1, d, a / (a + b)))
    real = float(close_pair(n, a, b))
    assert abs(v - real) < 1e-7 and abs(v2 - real) < 1e-4
    return real, v, v2


target_fun = target()
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for name, n in N.items():
        w = np.loadtxt(
            Path(__file__).with_name(name + ".csv"), delimiter=",", dtype=int
        ).tolist()
        print(name, lower(w, n))
        for i in [3, 4]:
            print(name, i, direct(n, w[i][5], w[5][i]))
