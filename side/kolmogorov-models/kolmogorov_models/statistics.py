"""Kolmogorov's probability and statistics: the axioms, the K-S test, Markov chains.

- ``ProbabilitySpace``: a finite space that checks Kolmogorov's 1933 axioms.
- ``ks_one_sample`` / ``ks_two_sample``: the Kolmogorov-Smirnov test, with the
  p-value from Kolmogorov's 1933 limiting distribution.
- ``MarkovChain``: the Chapman-Kolmogorov equation, stationary distribution,
  and the Kolmogorov reversibility criterion.
- ``k41_spectrum``: the 1941 turbulence law E(k) = C * eps^(2/3) * k^(-5/3).
"""

from __future__ import annotations

import math
import random


class ProbabilitySpace:
    """Finite outcomes with weights. Construction fails if the axioms do not hold."""

    def __init__(self, weights: dict, tolerance: float = 1e-9):
        if any(w < 0 for w in weights.values()):
            raise ValueError("axiom 1: every probability must be non-negative")
        if abs(sum(weights.values()) - 1.0) > tolerance:
            raise ValueError("axiom 2: the whole space must have probability 1")
        self.weights = dict(weights)

    def p(self, event) -> float:
        """Probability of an event: a set of outcomes or a predicate. Additivity (axiom 3) holds by construction."""
        if callable(event):
            return sum(w for o, w in self.weights.items() if event(o))
        return sum(self.weights[o] for o in set(event))

    def given(self, event, condition) -> float:
        keep = {o for o in self.weights if (condition(o) if callable(condition) else o in condition)}
        denominator = self.p(keep)
        if denominator == 0:
            raise ZeroDivisionError("conditioning on an event of probability zero")
        hit = {o for o in keep if (event(o) if callable(event) else o in event)}
        return self.p(hit) / denominator

    def expect(self, f) -> float:
        return sum(w * f(o) for o, w in self.weights.items())

    def independent(self, a, b, tolerance: float = 1e-9) -> bool:
        both = lambda o: (a(o) if callable(a) else o in a) and (b(o) if callable(b) else o in b)
        return abs(self.p(both) - self.p(a) * self.p(b)) <= tolerance


def kolmogorov_sf(x: float) -> float:
    """P(K > x) for Kolmogorov's limiting distribution: 2 * sum (-1)^(k-1) exp(-2 k^2 x^2)."""
    if x <= 0:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = (-1) ** (k - 1) * math.exp(-2 * k * k * x * x)
        total += term
        if abs(term) < 1e-16:
            break
    return min(1.0, max(0.0, 2 * total))


def ks_one_sample(sample, cdf) -> dict:
    """Largest gap between the sample's empirical distribution and ``cdf``; asymptotic p-value."""
    xs = sorted(float(v) for v in sample)
    n = len(xs)
    d = max(max((i + 1) / n - cdf(x), cdf(x) - i / n) for i, x in enumerate(xs))
    root = math.sqrt(n)
    return {"statistic": d, "p_value": kolmogorov_sf((root + 0.12 + 0.11 / root) * d), "n": n}


def ks_two_sample(a, b) -> dict:
    """Largest gap between two samples' empirical distributions; asymptotic p-value."""
    a, b = sorted(float(v) for v in a), sorted(float(v) for v in b)
    i = j = 0
    d = 0.0
    while i < len(a) and j < len(b):
        x = min(a[i], b[j])
        while i < len(a) and a[i] <= x:
            i += 1
        while j < len(b) and b[j] <= x:
            j += 1
        d = max(d, abs(i / len(a) - j / len(b)))
    effective = math.sqrt(len(a) * len(b) / (len(a) + len(b)))
    return {"statistic": d, "p_value": kolmogorov_sf((effective + 0.12 + 0.11 / effective) * d)}


class MarkovChain:
    def __init__(self, matrix):
        self.P = [[float(v) for v in row] for row in matrix]
        n = len(self.P)
        for row in self.P:
            if len(row) != n or any(v < 0 for v in row) or abs(sum(row) - 1) > 1e-9:
                raise ValueError("each row must be a probability distribution over the states")
        self.n = n

    @staticmethod
    def _multiply(a, b):
        n = len(a)
        return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

    def n_step(self, steps: int):
        """Transition probabilities over ``steps`` steps. Chapman-Kolmogorov: P(m+n) = P(m) P(n)."""
        result = [[1.0 if i == j else 0.0 for j in range(self.n)] for i in range(self.n)]
        base, k = self.P, steps
        while k:
            if k & 1:
                result = self._multiply(result, base)
            base = self._multiply(base, base)
            k >>= 1
        return result

    def stationary(self, iterations: int = 10000, tolerance: float = 1e-13):
        pi = [1.0 / self.n] * self.n
        for _ in range(iterations):
            new = [sum(pi[i] * self.P[i][j] for i in range(self.n)) for j in range(self.n)]
            if max(abs(x - y) for x, y in zip(new, pi)) < tolerance:
                return new
            pi = new
        return pi

    def reversible(self, tolerance: float = 1e-9) -> bool:
        """Detailed balance pi_i P_ij = pi_j P_ji (equivalent to Kolmogorov's loop criterion)."""
        pi = self.stationary()
        return all(abs(pi[i] * self.P[i][j] - pi[j] * self.P[j][i]) <= tolerance
                   for i in range(self.n) for j in range(self.n))

    def sample(self, steps: int, start: int = 0, seed: int = 0) -> list[int]:
        rng = random.Random(seed)
        state, out = start, []
        for _ in range(steps):
            state = rng.choices(range(self.n), self.P[state])[0]
            out.append(state)
        return out


def k41_spectrum(wavenumber: float, dissipation: float, constant: float = 1.5) -> float:
    """Kolmogorov's 1941 inertial-range energy spectrum."""
    return constant * dissipation ** (2 / 3) * wavenumber ** (-5 / 3)


def spectral_slope(wavenumbers, energies) -> float:
    """Least-squares slope of log E against log k. -5/3 is the K41 prediction."""
    xs = [math.log(k) for k in wavenumbers]
    ys = [math.log(e) for e in energies]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
