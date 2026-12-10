"""Shannon's measures of information (1948), from counts or from probabilities."""

from __future__ import annotations

import math
from collections import Counter


def _distribution(x) -> list[float]:
    """Accept a dict of probabilities or counts, a list of probabilities, or a sequence of samples."""
    if isinstance(x, dict):
        values = [float(v) for v in x.values()]
    else:
        x = list(x)
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x)
        if numeric and x and abs(sum(x) - 1.0) < 1e-9 and all(0 <= v <= 1 for v in x):
            values = [float(v) for v in x]
        else:
            values = [float(v) for v in Counter(x).values()]
    total = sum(values)
    return [v / total for v in values if v > 0]


def entropy(x) -> float:
    """H = -sum p log2 p, in bits. ``x`` is a distribution, a dict of counts, or raw samples."""
    return -sum(p * math.log2(p) for p in _distribution(x))


def joint_entropy(xs, ys) -> float:
    return entropy(list(zip(xs, ys)))


def conditional_entropy(xs, given) -> float:
    """H(X | Y) from paired samples."""
    return joint_entropy(xs, given) - entropy(list(given))


def mutual_information(xs, ys) -> float:
    """I(X; Y) = H(X) + H(Y) - H(X, Y), from paired samples."""
    return entropy(list(xs)) + entropy(list(ys)) - joint_entropy(xs, ys)


def kl_divergence(p: dict, q: dict) -> float:
    """D(p || q) in bits (Kullback and Leibler 1951, built on Shannon's measure). Infinite if q misses an outcome of p."""
    total = 0.0
    for outcome, pv in p.items():
        if pv > 0:
            qv = q.get(outcome, 0.0)
            if qv <= 0:
                return math.inf
            total += pv * math.log2(pv / qv)
    return total


def cross_entropy(p: dict, q: dict) -> float:
    return entropy(p) + kl_divergence(p, q)


def binary_entropy(p: float) -> float:
    return 0.0 if p in (0.0, 1.0) else -p * math.log2(p) - (1 - p) * math.log2(1 - p)
