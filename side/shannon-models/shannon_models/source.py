"""Shannon's models of a language source.

``NGramSource`` is the series of approximations to English in section 3 of
"A Mathematical Theory of Communication" (1948): choose each symbol by how
often it followed the previous ``order`` symbols in a sample text. Works on
letters (pass a str) or words (pass a list of words).

``guessing_entropy_bounds`` is the method of "Prediction and Entropy of
Printed English" (1951): have a predictor guess each next letter in order of
likelihood, record how many guesses it needed, and bound the entropy of the
text from the distribution of those guess counts.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict


class NGramSource:
    def __init__(self, order: int = 2):
        """``order`` symbols of context. 0 is Shannon's first-order approximation (frequencies only)."""
        self.order = order

    def fit(self, sequence):
        self.as_text = isinstance(sequence, str)
        seq = list(sequence)
        self.table: dict = defaultdict(Counter)
        for k in range(self.order + 1):
            for t in range(k, len(seq)):
                self.table[tuple(seq[t - k:t])][seq[t]] += 1
        self.alphabet = sorted(self.table[()])
        self.start = tuple(seq[: self.order])
        return self

    def _counts(self, history):
        """Counts after the longest suffix of the history that was seen."""
        history = tuple(history)[-self.order:] if self.order else ()
        while history and history not in self.table:
            history = history[1:]
        return self.table[history]

    def predict_proba(self, history=()) -> dict:
        counts = self._counts(history)
        total = sum(counts.values())
        return {s: c / total for s, c in counts.items()}

    def ranked(self, history=()) -> list:
        """Symbols in the order the model would guess them."""
        counts = self._counts(history)
        return [s for s, _ in sorted(counts.items(), key=lambda kv: (-kv[1], repr(kv[0])))] + \
               [s for s in self.alphabet if s not in counts]

    def generate(self, n: int, seed: int = 0, prompt=None):
        rng = random.Random(seed)
        out = list(self.start if prompt is None else prompt)
        for _ in range(n):
            counts = self._counts(out)
            out.append(rng.choices(list(counts), list(counts.values()))[0])
        return "".join(out) if self.as_text else out

    def entropy_rate(self) -> float:
        """Conditional entropy of the next symbol given ``order`` symbols, measured on the training text itself.

        This is the quantity Shannon called F_N. On the training text it is an underestimate for high orders.
        """
        total = bits = 0.0
        for history, counts in self.table.items():
            if len(history) != self.order:
                continue
            n = sum(counts.values())
            bits -= sum(c * math.log2(c / n) for c in counts.values())
            total += n
        return bits / total if total else 0.0

    def bits(self, sequence, floor: float = 1e-6) -> float:
        """Code length of new text. Unseen events are charged at ``floor`` probability, so this is finite and honest."""
        seq = list(sequence)
        total = 0.0
        for t in range(len(seq)):
            p = self.predict_proba(seq[max(0, t - self.order):t]).get(seq[t], 0.0)
            total -= math.log2(max(p * (1 - floor), floor))
        return total


def guess_counts(model: NGramSource, sequence) -> list[int]:
    """For each symbol, how many guesses the model needed (1 = right first time)."""
    seq = list(sequence)
    counts = []
    for t in range(len(seq)):
        order = model.ranked(seq[max(0, t - model.order):t])
        counts.append(order.index(seq[t]) + 1 if seq[t] in order else len(order) + 1)
    return counts


def guessing_entropy_bounds(counts) -> tuple[float, float]:
    """Shannon's 1951 lower and upper bounds, in bits per symbol, on the entropy of the text given the guesser.

    With q_i the fraction of symbols guessed on try i:
        sum_i i * (q_i - q_(i+1)) * log2(i)   <=   H   <=   -sum_i q_i log2 q_i
    """
    tally = Counter(counts)
    n = len(counts)
    top = max(tally)
    q = [tally.get(i, 0) / n for i in range(1, top + 2)]
    upper = -sum(v * math.log2(v) for v in q if v > 0)
    lower = sum(i * (q[i - 1] - q[i]) * math.log2(i) for i in range(1, top + 1))
    return lower, upper
