"""Construct binary RankCS instances for the fixed five-component mixture.

The *logical* table has polynomially many columns, but even a triangle
leads to huge constants.  Keep equal columns and repeated rows compressed.
Nothing in this file needs a MILP solver or a floating-point logarithm.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

GRID = (3, 6, 12, 25, 50)  # denominators 100
H = 20


def pairs(n):
    return n * (n - 1) // 2


def wealth(up, down=0):
    """Exact unadjusted pair wealth after 'up' wins and 'down' losses."""
    return Fraction(sum(pow(100 + x, up) * pow(100 - x, down) for x in GRID), 5 * pow(100, up + down))


def first_win(target):
    a, b = 0, 1
    while wealth(b) < target:
        b *= 2
    while a + 1 < b:
        m = (a + b) // 2
        if wealth(m) >= target:
            b = m
        else:
            a = m
    return b


def private_rows(span, models):
    """Find r with (1-.03^2)^r * (1+.5)^span < 1/(16 M^2).

    (1-.03^2)^1024 < 1/2 and (1+.5) < 2 suffice.
    """
    return 1024 * (span + 2 * models.bit_length() + 4)


@dataclass(frozen=True)
class Reduction:
    n: int
    edges: tuple[tuple[int, int], ...]
    k: int
    q: int
    variables: tuple[tuple[int, ...], ...]
    anchors: tuple[int, ...]
    query_wins: int
    step: int
    r: int
    base: int
    residual: Fraction

    @property
    def models(self):
        return sum(self.anchors) + sum(map(sum, self.variables)) + 2

    @property
    def observed(self):
        return self.r * (self.n + 2) + max((len(self.anchors) - 1) * self.step, self.query_wins)

    @property
    def population(self):
        """Optional finite-table embedding. Pad with all-zero rows."""
        return self.observed + 1280 * (self.models * self.observed) ** 2

    def groups(self):
        """Yield (private identifier, suffix height, column multiplicity).

        In the first (n+2)r rows a column is 1 exactly on its private
        r-row block. Suffix height b means b leading ones then zeros.
        The last two columns, in order, are the query j,l.
        """
        for i, chain in enumerate((self.anchors, *self.variables)):
            for pos, multiplicity in enumerate(chain):
                yield i, pos * self.step, multiplicity
        yield self.n + 1, self.query_wins, 1
        yield self.n + 1, 0, 1

    def cut(self, bits):
        return sum(bits[i] != bits[j] for i, j in self.edges)

    def levels(self, bits):
        """A placement that puts each variable on the prefix or suffix."""
        if len(bits) != self.n or not set(bits) <= {0, 1}:
            raise ValueError("need n binary labels")
        h = len(self.anchors)
        return [*range(h), *(t + s for s in bits for t in range(h - 1)), 1, 1]

    def sizes(self, bits):
        bins = list(self.anchors)
        for offset, weights in zip(bits, self.variables):
            for r, w in enumerate(weights):
                bins[r + offset] += w
        bins[1] += 2
        return bins

    def surplus(self, bits):
        """H|T|-sum E with the small residual wealths omitted."""
        same = sum(pairs(c) for _, _, c in self.groups())
        return (
            H * (pairs(self.models) + sum(map(pairs, self.sizes(bits))))
            - 2 * same
            - wealth(self.query_wins)
        )

    def predicted(self, bits):
        p = sum(bits)
        return (
            H * (self.q**2 * (self.cut(bits) - self.k) + self.q**2 // 2 - p * (self.n - p)) - self.residual
        )


def reduce_cut(n, edges, k):
    """Unweighted simple MAX-CUT with 1 <= k <= |edges|."""
    E = tuple(sorted(tuple(sorted(e)) for e in edges))
    if not 1 <= k <= len(E) or len(E) != len(set(E)) or not all(0 <= i < j < n for i, j in E):
        raise ValueError("expected nontrivial simple MAX-CUT instance")
    h = 6 * len(E) + 12
    q = 16 * n
    V = [[1] * (h - 1) for _ in range(n)]
    for t, (i, j) in enumerate(E):
        a = 10 + 6 * t
        V[i][a] += q
        V[j][a + 1] += q
        V[j][a + 3] += q
        V[i][a + 4] += q
    V = tuple(map(tuple, V))
    u = 2 + sum(map(sum, V))
    a0 = 2**18 * h * h * u * u
    R = a0 // (16 * u)

    # The baseline puts every variable in the prefix and both query
    # vertices on the second anchor. This has no cut-edge bonuses.
    def weights(a, roots):
        W = [a] + [2 * a] * (h - 2) + [a]
        W[1] += R
        for t, y in enumerate(roots):
            W[2 * t + 2] += y
            W[2 * t + 3] -= y
        return tuple(W)

    variable_copies = sum(pairs(c) for v in V for c in v)
    vv = pairs(n) * (h - 1) + (n - 1) * (u - 2 - n * (h - 1))

    def value(a, roots=()):
        M = 2 * (h - 1) * a + R + u
        copies = sum(pairs(x) for x in weights(a, roots)) + variable_copies
        av = 2 * a * (u - 2) - n * a + n * R
        aux = 2 * (2 * a + R + n) + 1
        return H * pairs(M) + (H - 2) * copies + H * (av + vv + aux)

    bump = H * q**2 * (2 * k - 1) // 2
    t = first_win(value(a0) + bump)
    target = wealth(t) - bump
    a, b = a0, 3 * a0
    assert value(a) <= target < value(b)
    while a + 1 < b:
        m = (a + b) // 2
        if value(m) <= target:
            a = m
        else:
            b = m
    x = (target - value(a)) // (H - 2)
    roots = []
    for _ in range(4):
        roots.append(isqrt(x))
        x -= roots[-1] ** 2
    assert 2 * max(roots) < R and x < 32 * n
    base = value(a, roots)
    residual = target - base
    assert 0 <= residual < 18 * (32 * n + 1)
    anchor = weights(a, roots)
    M = sum(anchor) + u
    # (.97)^32 < 1/2. One large gap forces every within-chain
    # comparison while making its reverse negligible.
    step = 32 * (2 * M.bit_length() + 6)
    span = max(t, (h - 1) * step)
    r = private_rows(span, M)
    return Reduction(n, E, k, q, V, anchor, t, step, r, base, residual)
