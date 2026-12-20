"""A separate i.i.d. RankCS mixture example with a small predictable reserve.

For common, fully observed, independent and identically distributed rows only.
Use the same fixed panel and scoring rule throughout. See the note for limits.
"""

import numpy as np
from scipy.special import logsumexp


DEFAULT = np.array([0.03, 0.06, 0.12, 0.25, 0.5])
SMALL = np.exp2(-np.arange(6, 13))
FIXED = np.concatenate((DEFAULT, SMALL[:-1]))
CAP = 2.0**-12


def tail_bet(total, variation):
    """Sums are from strictly earlier rows. Never use the next row to set its bet."""
    den = 1 + variation
    return np.minimum(CAP, np.maximum(1 / np.sqrt(den), total / den))


class ReserveMixture:
    """Full-observation i.i.d. evidence for a uniform RankCS solver.

    update(row) returns the current log evidence. Feed it to the same
    persistent certifier at the chosen reporting times. Do not retire providers.
    Changing the bet changes the statistical method, unlike changing solvers.
    """

    def __init__(self, n_models):
        if type(n_models) is not int or n_models < 2:
            raise ValueError("need at least two models")
        self.n_models = n_models
        self.t = 0
        self._totals = np.zeros((n_models, n_models))
        self._variation = np.zeros_like(self._totals)
        self._fixed = np.zeros((n_models, n_models, len(FIXED)))
        self._last = np.zeros_like(self._totals)

    def _step(self, row):
        bet = tail_bet(self._totals, self._variation)
        z = row[:, None] - row[None, :]
        self._last += np.log1p(bet * z)
        self._totals += z
        self._variation += z * z
        self._fixed += np.log1p(z[:, :, None] * FIXED)
        self.t += 1

    def update(self, row):
        return self.extend(np.asarray(row)[None, :])

    def extend(self, rows):
        """Process a block and report at its end. Rows must be actual i.i.d. draws."""
        x = np.asarray(rows, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != self.n_models
            or not len(x)
            or not np.all((x >= 0) & (x <= 1))
        ):
            raise ValueError("provide a nonempty block of complete rows in [0,1]")
        if self.t + len(x) <= 2**24 and np.all((x == 0) | (x == 1)):
            # The last bet is still fixed. For binary scores, sufficient statistics
            # for every component are directional wins and losses.
            win = x.T @ (1 - x)
            self._fixed += win[:, :, None] * np.log1p(FIXED) + win.T[
                :, :, None
            ] * np.log1p(-FIXED)
            self._last += win * np.log1p(CAP) + win.T * np.log1p(-CAP)
            self._totals += win - win.T
            self._variation += win + win.T
            self.t += len(x)
        else:
            for row in x:
                self._step(row)
        return self.log_wealth()

    def log_wealth(self):
        old = logsumexp(self._fixed[:, :, :5], axis=-1) - np.log(5)
        fine = np.logaddexp(
            logsumexp(self._fixed[:, :, 5:], axis=-1), self._last
        ) - np.log(7)
        result = np.logaddexp(old, fine) - np.log(2)
        np.fill_diagonal(result, -np.inf)
        return result
