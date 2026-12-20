"""Arithmetic replay of the permanent-retirement example."""

from fractions import Fraction as F
from itertools import permutations, product

import numpy as np
import pytest

from hardness import wealth
from rankcs_accel.rescue import TopKRun
from rankcs_accel import log_wealth_paths


def replay(method):
    orderings = {r for r in product(range(3), repeat=3) if set(r) == set(range(max(r) + 1))}
    assert len(orderings) == 13
    for n in range(1, 32):
        up = (n + 1) // 2
        down = n // 2
        E = [
            [0, wealth(0, up), wealth(0, down)],
            [wealth(up), 0, wealth(up, down)],
            [wealth(down), wealth(down, up), 0],
        ]
        if method == "exact":
            for r in orderings.copy():
                if sum(E[i][j] - 20 for i, j in permutations(range(3), 2) if r[i] <= r[j]) >= 0:
                    orderings.remove(r)
            D = {(i, j) for i, j in permutations(range(3), 2) if all(r[i] > r[j] for r in orderings)}
        else:
            D = {
                (i, j)
                for i, j, k in permutations(range(3))
                if E[i][j] + (min(E[i][k], E[k][j]) if method == "shortcut" else 0) >= 120
            }
        if D:
            assert D == {(1, 0)}
            assert {(0, 2, 1), (0, 1, 2)} <= orderings
            assert E[0][1] < 1 and E[0][2] < 1
            return n
    raise AssertionError


@pytest.mark.parametrize("method", ("exact", "shortcut", "bonferroni"))
def test_false_exit_and_rescue(method):
    t = 29 if method == "exact" else 31
    assert replay(method) == t
    for grace in (None, 40):
        run = TopKRun(3, 1, method=method, grace=grace)
        trace = []
        for n in range(1, t + 1):
            assert run.requested.all()
            x = [0, n % 2, 1 - n % 2]
            trace.append(x)
            run.update(x)
            assert not run.done
        assert run.status.tolist() == [-1, 0, 0]
        for s in range(t + 1, 41):
            x = [1, 0, 0]
            trace.append(x)
            assert run.requested.tolist() == [False, True, True]
            run.update(np.where(run.requested, x, np.nan))
        for s in range(41, 102):
            assert run.requested.tolist() == [grace is not None, True, True]
            x = [1, 0, 0]
            trace.append(x)
            run.update(np.where(run.requested, x, np.nan))
            if run.done:
                break
        # Compare each component mix with a fresh stream containing
        # exactly the items jointly evaluated for that pair.
        for a, b in permutations(range(3), 2):
            stream = np.array(trace)
            if 0 in (a, b):
                stream = np.vstack([stream[:t], stream[40:]]) if grace else stream[:t]
            expected = log_wealth_paths(stream[:, [a, b]], bet="mixture")[-1, 0, 1]
            assert run._seq.wealth.log_wealth[a, b] == pytest.approx(expected)
        if grace:
            assert run.done
            assert run.evaluations == 3 * run.rounds - (40 - t)
            if method == "exact":
                assert run.failed and run.rounds == 77
                with pytest.raises(RuntimeError):
                    _ = run.status
            else:
                # On this already erroneous path, B>A and then A>C
                # certify the wrong winner by transitive closure.
                assert not run.failed and run.rounds == 81
                assert run.status.tolist() == [-1, 1, -1]
            with pytest.raises(RuntimeError):
                run.update(x)
        else:
            assert not run.done and not run.failed
            assert run.evaluations == 2 * run.rounds + t


def test_powered_supermartingale_bounds():
    assert (F(3, 4) * F(1, 1000)) < F(3, 100) / 24
    assert F(3, 2) ** 3 < F(7, 5) ** 4
    assert 12**4 < 50**3


def test_regular_stop():
    for g in (None, 0, 10, 300):
        run = TopKRun(5, 2, grace=g, method="shortcut")
        for _ in range(100):
            run.update(np.where(run.requested, [0, 1, 0, 1, 0], np.nan))
            if run.done:
                break
        assert run.done and not run.failed
        assert run.status.tolist() == [-1, 1, -1, 1, -1]
        assert not run.requested.any()


def test_grace_validation():
    with pytest.raises(ValueError):
        TopKRun(2, 2, grace=2)
    with pytest.raises(TypeError):
        TopKRun(5, 4, grace=1.3)
    with pytest.raises(ValueError):
        TopKRun(5, 4, grace=-1)
