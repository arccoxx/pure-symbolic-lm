"""Choosing a model by total description length (two-part codes).

Kolmogorov's 1965 proposal read as a recipe: the best explanation of data is
the one for which (bits to state the model) + (bits to state the data given
the model) is smallest. With a computable model class this is a procedure
(Rissanen's minimum description length, Wallace's minimum message length).

    MarkovOrderSelector(max_order=6).fit(sequence).order_
    PolynomialDegreeSelector(max_degree=8).fit(x, y).degree_
"""

from __future__ import annotations

import math
from collections import Counter


class MarkovOrderSelector:
    """Pick the order of a Markov chain over any hashable symbols by two-part code length."""

    def __init__(self, max_order: int = 6):
        self.max_order = max_order

    def fit(self, sequence):
        seq = list(sequence)
        n = len(seq)
        alphabet = sorted(set(seq), key=repr)
        a = max(len(alphabet), 2)
        self.table_ = []
        for order in range(self.max_order + 1):
            if order >= n:
                break
            context_counts: dict = {}
            for t in range(order, n):
                context_counts.setdefault(tuple(seq[t - order:t]), Counter())[seq[t]] += 1
            data_bits = 0.0
            for counts in context_counts.values():
                total = sum(counts.values())
                data_bits -= sum(c * math.log2(c / total) for c in counts.values())
            data_bits += order * math.log2(a)                       # the first ``order`` symbols, sent raw
            parameters = (a ** order) * (a - 1)
            model_bits = 0.5 * parameters * math.log2(max(n, 2))     # each parameter to precision 1/sqrt(n)
            self.table_.append({"order": order, "model_bits": model_bits, "data_bits": data_bits,
                                "total_bits": model_bits + data_bits})
        best = min(self.table_, key=lambda r: r["total_bits"])
        self.order_ = best["order"]
        self.bits_ = best["total_bits"]
        return self


def _solve(matrix, rhs):
    """Gaussian elimination with partial pivoting."""
    n = len(rhs)
    m = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        if abs(m[col][col]) < 1e-12:
            raise ZeroDivisionError("singular system")
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


class PolynomialDegreeSelector:
    """Pick a polynomial degree for y = f(x) + noise by two-part code length."""

    def __init__(self, max_degree: int = 8):
        self.max_degree = max_degree

    def fit(self, x, y):
        x, y = [float(v) for v in x], [float(v) for v in y]
        n = len(x)
        lo, hi = min(x), max(x)
        scaled = [(2 * (v - lo) / (hi - lo) - 1) if hi > lo else 0.0 for v in x]     # keeps the system well conditioned
        self._range = (lo, hi)
        self.table_, fits = [], {}
        for degree in range(min(self.max_degree, n - 2) + 1):
            powers = [[v ** k for k in range(degree + 1)] for v in scaled]
            gram = [[sum(p[i] * p[j] for p in powers) for j in range(degree + 1)] for i in range(degree + 1)]
            moment = [sum(p[i] * t for p, t in zip(powers, y)) for i in range(degree + 1)]
            try:
                coef = _solve(gram, moment)
            except ZeroDivisionError:
                break
            rss = sum((t - sum(c * p[k] for k, c in enumerate(coef))) ** 2 for p, t in zip(powers, y))
            variance = max(rss / n, 1e-12)
            data_bits = 0.5 * n * math.log2(2 * math.pi * math.e * variance)
            model_bits = 0.5 * (degree + 2) * math.log2(n)           # coefficients and the noise level
            fits[degree] = coef
            self.table_.append({"degree": degree, "model_bits": model_bits, "data_bits": data_bits,
                                "total_bits": model_bits + data_bits})
        best = min(self.table_, key=lambda r: r["total_bits"])
        self.degree_ = best["degree"]
        self.coef_ = fits[self.degree_]
        return self

    def predict(self, x):
        lo, hi = self._range
        out = []
        for v in x:
            s = (2 * (float(v) - lo) / (hi - lo) - 1) if hi > lo else 0.0
            out.append(sum(c * s ** k for k, c in enumerate(self.coef_)))
        return out
