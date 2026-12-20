"""Retire temporarily, with a deterministic return to full scoring on i.i.d. items."""

from __future__ import annotations

import operator

import numpy as np

from . import RankConfidenceSequence, top_k_status


class TopKRun:
    """One row per update. A positive grace period is only for i.i.d. data.

    'grace=None' means permanent retirement, 'grace=0' means full scoring.
    Read 'requested' BEFORE generating scores. Stop at 'done'. Failure is a
    detectable error, not a valid ranking. This class doesn't change rcs.
    """

    def __init__(self, n_models, k, *, grace, alpha=0.05, method="auto"):
        self.n_models = operator.index(n_models)
        self.k = operator.index(k)
        if not 1 <= self.k < self.n_models:
            raise ValueError("need 1 <= k < n_models")
        self.grace = None if grace is None else operator.index(grace)
        if self.grace is not None and self.grace < 0:
            raise ValueError("negative grace")
        self._seq = RankConfidenceSequence(n_models, alpha, method=method, population_size=None)
        self.done = False
        self.failed = False
        self._status = np.zeros(self.n_models, dtype=int)
        self._requested = np.ones(self.n_models, dtype=bool)

    @property
    def status(self):
        if self.failed:
            raise RuntimeError("ranking failure")
        return self._status.copy()

    @property
    def requested(self):
        return self._requested.copy()

    @property
    def evaluations(self):
        return self._seq.evaluations

    @property
    def rounds(self):
        return self._seq.t

    def update(self, scores):
        if self.done:
            raise RuntimeError("already stopped")
        # The wealth stream has no finite-population offset. Its mixture
        # bettor updates exactly and only at joint observations.
        self._seq.wealth.active[:] = self._requested
        report = self._seq.update(scores)
        self.failed = bool(report.failed)
        if not self.failed:
            self._status = top_k_status(report.dominance, self.k)
        self.done = self.failed or self._status.all().item()
        if self.done:
            self._requested.fill(False)
        elif self.grace is not None and self.rounds >= self.grace:
            self._requested.fill(True)
        else:
            self._requested = self._status == 0
        return report
