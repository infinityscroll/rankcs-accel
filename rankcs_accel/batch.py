"""Optional batch computation of the fixed five-component RankCS mixture.

All models scored at each row. Never use this for paused or retired columns.
The default mode keeps the order of additions in the online implementation.
"""

from __future__ import annotations

import numpy as np
from .wealth import MIXTURE_GRID, DEFAULT_DELTA


def mixture_paths(
    scores,
    *,
    population_size=None,
    at=None,
    delta=DEFAULT_DELTA,
    bound_floor=None,
    component_form=False,
    block=None,
):
    """Compute the same real-valued mixture on a precomputed table.

    In component form the log-sum-exp is taken only at requested looks.
    This is numerically distinct from accumulating the logs of blended
    one-step bets. Use the default for the reference operation order.
    """
    x = np.asarray(scores, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("need a finite table in [0,1] with >=2 models")
    n, m = x.shape
    if population_size is not None and (
        not isinstance(population_size, (int, np.integer)) or not max(1, n) <= population_size <= 2**53
    ):
        raise ValueError("invalid population size")
    if not 0 < delta <= 1 or delta - 1.0 == -1.0:
        raise ValueError("invalid clip")
    if bound_floor is not None and not -1 < bound_floor <= 1:
        raise ValueError("invalid floor")
    if block is None:
        block = max(1, (1 << 17) // (m * m))
    if not isinstance(block, (int, np.integer)) or block < 1:
        raise ValueError("block must be positive")
    times = np.arange(1, n + 1) if at is None else np.asarray(at)
    if times.ndim != 1 or (
        times.size
        and (
            times.dtype.kind not in "iu" or np.any(times[1:] <= times[:-1]) or times[0] < 1 or times[-1] > n
        )
    ):
        raise ValueError("invalid looks")
    out = np.empty((times.size, m, m))
    if not times.size:
        return out
    times = times.astype(int)
    limit = int(times[-1])
    cum = np.zeros((m, m))
    running = np.zeros_like(cum)
    capital = np.zeros((len(MIXTURE_GRID), m, m))
    diag = np.arange(m)
    row = 0
    for start in range(0, limit, block):
        end = min(start + block, limit)
        stop = int(np.searchsorted(times, end, side="right"))
        wanted = times[row:stop] - 1 - start
        data = x[start:end]
        y = data[:, :, None] - data[:, None, :]
        y[:, diag, diag] = 0.0
        if population_size is not None:
            before = np.empty((len(data) + 1, m, m))
            before[0] = cum
            before[1:] = y
            np.cumsum(before, axis=0, out=before)
            cum[:] = before[-1]
            b = before[:-1]
            b /= (np.arange(start, end, dtype=float) - population_size)[:, None, None]
            np.clip(b, max(-1 + delta, bound_floor if bound_floor is not None else -1.0), 1.0, out=b)
            y -= b
            y /= 1.0 + b
        if component_form:
            logs = np.empty((len(MIXTURE_GRID), len(wanted), m, m))
        else:
            logs = np.empty((len(MIXTURE_GRID), len(data), m, m))
        for k, lam in enumerate(MIXTURE_GRID):
            u = np.empty((len(data) + 1, m, m))
            u[0] = capital[k]
            np.multiply(y, lam, out=u[1:])
            np.log1p(u[1:], out=u[1:])
            np.cumsum(u, axis=0, out=u)
            capital[k] = u[-1]
            logs[k] = u[wanted + 1] if component_form else u[:-1]
        peak = logs.max(axis=0)
        logs -= peak
        np.exp(logs, out=logs)
        denominator = logs.sum(axis=0)
        if component_form:
            out[row:stop] = peak + np.log(denominator / len(MIXTURE_GRID))
        else:
            logs *= np.asarray(MIXTURE_GRID)[:, None, None, None]
            lam = logs.sum(axis=0) / denominator
            u[0] = running
            np.log1p(lam * y, out=u[1:])
            np.cumsum(u, axis=0, out=u)
            running[:] = u[-1]
            out[row:stop] = u[wanted + 1]
        row = stop
    out[:, diag, diag] = -np.inf
    return out
