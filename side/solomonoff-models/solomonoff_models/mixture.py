"""Bayesian mixture: Solomonoff induction over a class you can actually enumerate.

Solomonoff's predictor is a mixture of every computable model, each weighted
by 2 to the minus its description length. That sum cannot be computed. Restrict
it to a list of models you supply, and it can:

    M(x) = sum over models m of  2^(-K(m)) * m(x)

The convergence theorem (Solomonoff 1978) survives the restriction, and this
class lets you check it. If the data really come from model m* in the list,
then over the whole sequence

    expected total of ( M(next=1) - m*(next=1) )^2   <=   (ln 2 / 2) * K(m*)

So the price of not knowing which model is right is a fixed number of mistakes,
set by how many bits it takes to name the right model, however long the
sequence runs.
"""

from __future__ import annotations

import math

from .base import SequenceModel


class BayesMixture(SequenceModel):
    """Mixture of sequence models with prior weight 2^(-complexity_bits)."""

    def __init__(self, models, complexity_bits=None):
        self.models = list(models)
        if not self.models:
            raise ValueError("at least one model is needed")
        if complexity_bits is None:
            complexity_bits = [math.log2(len(self.models))] * len(self.models)
        self.complexity_bits = [float(b) for b in complexity_bits]
        if len(self.complexity_bits) != len(self.models):
            raise ValueError("one complexity per model")
        total = sum(2.0 ** -b for b in self.complexity_bits)
        if total > 1.0 + 1e-9:
            raise ValueError("prior weights 2^-bits sum to more than 1; they must form a (semi)measure")
        self.reset()

    def reset(self) -> None:
        for model in self.models:
            model.reset()
        # log2 of prior weight times likelihood so far, per model
        self.log_weight = [-b for b in self.complexity_bits]

    def _posterior(self) -> list[float]:
        top = max(self.log_weight)
        raw = [2.0 ** (w - top) for w in self.log_weight]
        total = sum(raw)
        return [r / total for r in raw]

    def posterior(self) -> list[float]:
        """Current belief in each model."""
        return self._posterior()

    def p_one(self) -> float:
        return sum(w * m.p_one() for w, m in zip(self._posterior(), self.models))

    def update(self, bit: int) -> None:
        for i, model in enumerate(self.models):
            p = model.p_one()
            p = p if bit else 1.0 - p
            self.log_weight[i] += math.log2(p) if p > 0 else -math.inf
            model.update(bit)

    def error_bound(self, index: int) -> float:
        """Solomonoff's bound on total expected squared error if model ``index`` is the truth."""
        return math.log(2) / 2 * self.complexity_bits[index]


class FixedSource(SequenceModel):
    """A source with a fixed rule: P(next=1) is ``rule(history)``. Used as a known truth in tests."""

    def __init__(self, rule, name: str = "source"):
        self.rule = rule
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.history: list[int] = []

    def update(self, bit: int) -> None:
        self.history.append(bit)

    def p_one(self) -> float:
        return float(self.rule(self.history))


def squared_error_total(mixture: BayesMixture, truth_index: int, length: int, runs: int, seed: int = 0) -> float:
    """Average over ``runs`` sampled sequences of the summed squared prediction error against the truth."""
    import random

    rng = random.Random(seed)
    total = 0.0
    for _ in range(runs):
        mixture.reset()
        truth = mixture.models[truth_index]
        for _ in range(length):
            p_true = truth.p_one()
            total += (mixture.p_one() - p_true) ** 2
            mixture.update(1 if rng.random() < p_true else 0)
    return total / runs
