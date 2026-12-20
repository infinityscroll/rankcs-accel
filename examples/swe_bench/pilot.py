"""Check a stock rank-confidence-sequences 0.1.0 ILP run in memory, after the evaluation.

Keep your original calls to observe, update, report and retire. Call capture
after every report and before observing a new item. The trial never replaces
a method or decides which scores to request. Use one thread per sequence.
"""

from __future__ import annotations

import platform
from importlib.metadata import version
from time import perf_counter_ns

import numpy as np
import rcs
import scipy
from rankcs_accel import FastExactCertifier


class Pilot:
    """Record reference comparison decisions and replay both solvers on the same evidence."""

    def __init__(self, sequence, *, max_bytes=64 * 1024 * 1024):
        self.versions = {
            "rank-confidence-sequences": version("rank-confidence-sequences"),
            "rankcs-accel": version("rankcs-accel"),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "python": platform.python_version(),
        }
        # In 0.1.0 _t counts reports from zero. A guard catches missed calls,
        # including repeated reports issued without observing another item.
        if (
            self.versions["rank-confidence-sequences"] != "0.1.0"
            or self.versions["rankcs-accel"] != "0.1.0"
        ):
            raise ValueError("This pilot targets version 0.1.0 of both packages.")
        if (
            not isinstance(sequence, rcs.RankConfidenceSequence)
            or type(sequence.certifier) is not rcs.ExactILPCertifier
        ):
            raise ValueError("Use an original rcs sequence with method='ilp'.")
        self.source = sequence
        self.ref = sequence.certifier
        if self.ref._t != -1:
            raise ValueError("Start before the first report.")
        self.m = self.ref.n_models
        self.alpha = self.ref.alpha
        self.limit = max_bytes
        self.stored_bytes = 0
        self._frames = []
        self._issue = None

    def _valid(self, offset=0):
        return (
            self.source.certifier is self.ref
            and self.source.alpha == self.alpha == self.ref.alpha
            and self.ref._t + 1 == len(self._frames) + offset
        )

    def capture(self, report):
        """Record one stock report. False invalidates this check, leaving the evaluation alone."""
        if self._issue:
            return False
        if (
            not self._valid(1)
            or report.t != self.source.t
            or not np.array_equal(report.dominance, self.ref.dominance())
        ):
            self._issue = "missing, duplicate or stale report"
        elif report.failed or self.ref.failed:
            self._issue = "reference confidence set failed"
        elif self.ref.n_unresolved:
            self._issue = "reference abstained"
        else:
            log = self.source.wealth.log_wealth
            bits = np.packbits(report.dominance)
            size = log.nbytes + bits.nbytes
            if self.stored_bytes + size > self.limit:
                self._issue = "snapshot buffer full"
            else:
                self._frames.append((log.copy(), bits))
                self.stored_bytes += size
        return self._issue is None

    def replay(self, *, fast_first=False):
        """Time only certifier.update. No model or statistical update runs a second time."""
        result = {
            "status": "inspect",
            "versions": self.versions.copy(),
            "models": int(self.m),
            "alpha": float(self.alpha),
            "reports": len(self._frames),
            "decisions": int(len(self._frames) * self.m * (self.m - 1)),
            "captured_bytes": self.stored_bytes,
            "fast_first": bool(fast_first),
        }
        if self._issue or not self._valid() or not self._frames:
            result["reason"] = self._issue or "missing reports"
            return result
        order = ["ilp", "fast-ilp"]
        if fast_first:
            order.reverse()
        timings = {}
        for name in order:
            factory = rcs.ExactILPCertifier if name == "ilp" else FastExactCertifier
            solver = factory(self.m, self.alpha)
            elapsed = []
            for index, (e, bits) in enumerate(self._frames, 1):
                before = perf_counter_ns()
                decisions = solver.update(e)
                elapsed.append(perf_counter_ns() - before)
                if (
                    solver.failed
                    or solver.n_unresolved
                    or not np.array_equal(np.packbits(decisions), bits)
                ):
                    result.update(
                        reason="failure, abstention or mismatch",
                        solver=name,
                        report=index,
                    )
                    return result
            timings[name] = {
                "milliseconds": sum(elapsed) / 1e6,
                "p95_ms": float(np.percentile(elapsed, 95)) / 1e6,
                "integer_solves": int(solver.n_ilp_solves),
            }
        if not timings["fast-ilp"]["milliseconds"] > 0:
            result["reason"] = "invalid clock"
            return result
        result.update(
            status="match",
            solver_only=timings,
            solver_only_ratio=timings["ilp"]["milliseconds"]
            / timings["fast-ilp"]["milliseconds"],
        )
        return result
