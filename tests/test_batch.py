"""Compare the vectorized and online accumulation orders."""

import numpy as np
import pytest
from rankcs_accel.batch import mixture_paths
from rankcs_accel import log_wealth_paths


@pytest.mark.parametrize("m", [2, 3, 7, 8, 20])
@pytest.mark.parametrize("extra", [None, 0, 7])
@pytest.mark.parametrize("floor", [None, 0.0, -0.876])
def test_blocks(m, extra, floor):
    x = np.random.default_rng(49581 + m).random((79, m))
    n = None if extra is None else len(x) + extra
    kw = dict(at=[1, 2, 12, 13, 14, 46, 78, 79], bound_floor=floor, population_size=n)
    ref = log_wealth_paths(x, bet="mixture", **kw)
    for block in [1, 13, None]:
        y = mixture_paths(x, block=block, **kw)
        np.testing.assert_allclose(y, ref, atol=1e-12, rtol=1e-13)
        short = mixture_paths(x, block=block, component_form=True, **kw)
        np.testing.assert_allclose(short, ref, atol=1e-12, rtol=1e-13)


def test_empty_and_extremes():
    x = np.tile([1, 0, 0, 1], (200, 1))
    assert mixture_paths(x, at=[]).shape == (0, 4, 4)
    assert mixture_paths(x[:0]).shape == (0, 4, 4)
    for delta in [1.0, 0.001]:
        for kw in [dict(population_size=len(x), delta=delta), dict(delta=delta)]:
            ref = log_wealth_paths(x, bet="mixture", **kw)
            for direct in [False, True]:
                np.testing.assert_allclose(
                    mixture_paths(x, component_form=direct, **kw), ref, rtol=1.0e-13, atol=1.0e-12
                )


def test_reject_invalid():
    x = np.zeros((5, 3))
    for kw in [
        dict(at=[0]),
        dict(at=[3, 2]),
        dict(at=[1, 1]),
        dict(at=[0.5]),
        dict(at=[6]),
        dict(block=0),
        dict(population_size=4),
        dict(delta=0),
        dict(bound_floor=2),
    ]:
        with pytest.raises(ValueError):
            mixture_paths(x, **kw)
    with pytest.raises(ValueError):
        mixture_paths(x + np.nan)
