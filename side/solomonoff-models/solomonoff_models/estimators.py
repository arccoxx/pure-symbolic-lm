"""The simplest inductive rules: count zeros and ones.

Solomonoff's 1964 paper (Part II, the Bernoulli sequence) derives the rule for
a coin of unknown bias from the universal prior and arrives at Laplace's rule
of succession: after a ones and b zeros, P(next is 1) = (a + 1) / (a + b + 2).
The Krichevsky-Trofimov rule uses 1/2 in place of 1 and is the one used inside
context-tree weighting, because its worst-case cost is smaller.
"""

from __future__ import annotations

from .base import SequenceModel


class LaplaceRule(SequenceModel):
    """P(1) = (ones + 1) / (n + 2)."""

    alpha = 1.0

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.ones = 0
        self.zeros = 0

    def update(self, bit: int) -> None:
        if bit:
            self.ones += 1
        else:
            self.zeros += 1

    def p_one(self) -> float:
        return (self.ones + self.alpha) / (self.ones + self.zeros + 2 * self.alpha)


class KTEstimator(LaplaceRule):
    """Krichevsky-Trofimov: P(1) = (ones + 1/2) / (n + 1)."""

    alpha = 0.5


class MarkovModel(SequenceModel):
    """Order-k Markov model: a Krichevsky-Trofimov counter for each k-bit context."""

    def __init__(self, order: int = 1):
        if order < 0:
            raise ValueError("order must be 0 or more")
        self.order = order
        self.reset()

    def reset(self) -> None:
        self.counts: dict[tuple, list[int]] = {}
        self.history: list[int] = []

    def _context(self) -> tuple:
        k = self.order
        recent = self.history[-k:] if k else []
        return tuple([0] * (k - len(recent)) + recent)

    def update(self, bit: int) -> None:
        self.counts.setdefault(self._context(), [0, 0])[bit] += 1
        self.history.append(bit)

    def p_one(self) -> float:
        zeros, ones = self.counts.get(self._context(), (0, 0))
        return (ones + 0.5) / (zeros + ones + 1.0)
