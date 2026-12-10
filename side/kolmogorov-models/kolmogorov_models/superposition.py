"""Kolmogorov-Arnold models: a function of many variables built only from one-variable functions and addition.

Kolmogorov's 1957 theorem: every continuous f(x1..xn) on a cube can be written

    f(x) = sum over q of  Phi_q( sum over p of  phi_qp(x_p) )

with continuous one-variable functions. There are no "neurons" with a fixed
squashing function here; all the nonlinearity is in the learned curves. The
theorem's inner functions are wildly non-smooth, so it is not a recipe. What
is practical is the same shape with smooth, learnable curves (the 2024
"KAN" line of work).

``AdditiveModel`` is the one-layer case, f(x) = sum_p phi_p(x_p), with each
curve a short Fourier series. It is fitted exactly by least squares: no
gradient descent, standard library only.

``KolmogorovArnoldRegressor`` is the two-layer case and needs PyTorch.
"""

from __future__ import annotations

import math

from .mdl import _solve


def _features(row, lo, hi, harmonics):
    out = [1.0]
    for v, a, b in zip(row, lo, hi):
        s = math.pi * ((v - a) / (b - a) if b > a else 0.0)      # half a period across the range: no wrap-around
        for h in range(1, harmonics + 1):
            out.append(math.cos(h * s))
            out.append(math.sin(h * s))
    return out


class AdditiveModel:
    def __init__(self, harmonics: int = 4, ridge: float = 1e-6):
        self.harmonics, self.ridge = harmonics, ridge

    def fit(self, X, y):
        X = [[float(v) for v in row] for row in X]
        columns = list(zip(*X))
        self.lo, self.hi = [min(c) for c in columns], [max(c) for c in columns]
        rows = [_features(r, self.lo, self.hi, self.harmonics) for r in X]
        m = len(rows[0])
        gram = [[sum(r[i] * r[j] for r in rows) + (self.ridge if i == j else 0.0) for j in range(m)] for i in range(m)]
        moment = [sum(r[i] * float(t) for r, t in zip(rows, y)) for i in range(m)]
        self.coef_ = _solve(gram, moment)
        return self

    def predict(self, X):
        return [sum(c * f for c, f in zip(self.coef_, _features([float(v) for v in row], self.lo, self.hi, self.harmonics)))
                for row in X]

    def score(self, X, y) -> float:
        """R squared."""
        predicted = self.predict(X)
        mean = sum(y) / len(y)
        return 1 - sum((p - t) ** 2 for p, t in zip(predicted, y)) / sum((t - mean) ** 2 for t in y)


class KolmogorovArnoldRegressor:
    """f(x) = sum_q Phi_q( sum_p phi_qp(x_p) ), every curve a learned Fourier series. Needs PyTorch."""

    def __init__(self, width: int | None = None, harmonics: int = 4, steps: int = 1500, lr: float = 0.02, seed: int = 0):
        self.width, self.harmonics, self.steps, self.lr, self.seed = width, harmonics, steps, lr, seed

    def _basis(self, z):
        torch = self.torch
        h = torch.arange(1, self.harmonics + 1, dtype=z.dtype)
        angle = z.unsqueeze(-1) * h
        return torch.cat([torch.cos(angle), torch.sin(angle)], dim=-1)

    def _forward(self, X):
        torch = self.torch
        inner = torch.einsum("npk,qpk->nq", self._basis(X), self.inner)          # sum_p phi_qp(x_p)
        inner = torch.tanh(inner) * math.pi / 2                                   # keep the argument in one period
        return torch.einsum("nqk,qk->n", self._basis(inner), self.outer) + self.bias

    def fit(self, X, y):
        import torch

        self.torch = torch
        torch.manual_seed(self.seed)
        X = torch.tensor(X, dtype=torch.float64)
        y = torch.tensor(y, dtype=torch.float64)
        self.lo, self.hi = X.min(dim=0).values, X.max(dim=0).values
        scale = lambda t: math.pi * (t - self.lo) / (self.hi - self.lo).clamp_min(1e-12)
        self._scale = scale
        n_in = X.shape[1]
        width = self.width or 2 * n_in + 1                                        # Kolmogorov's count of outer terms
        self.inner = (0.3 * torch.randn(width, n_in, 2 * self.harmonics, dtype=torch.float64)).requires_grad_()
        self.outer = (0.3 * torch.randn(width, 2 * self.harmonics, dtype=torch.float64)).requires_grad_()
        self.bias = y.mean().clone().requires_grad_()
        optimiser = torch.optim.Adam([self.inner, self.outer, self.bias], lr=self.lr)
        for _ in range(self.steps):
            loss = ((self._forward(scale(X)) - y) ** 2).mean()
            optimiser.zero_grad(); loss.backward(); optimiser.step()
        return self

    def predict(self, X):
        torch = self.torch
        with torch.no_grad():
            return self._forward(self._scale(torch.tensor(X, dtype=torch.float64))).tolist()

    def score(self, X, y) -> float:
        predicted = self.predict(X)
        mean = sum(y) / len(y)
        return 1 - sum((p - t) ** 2 for p, t in zip(predicted, y)) / sum((t - mean) ** 2 for t in y)
