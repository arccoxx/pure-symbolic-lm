"""One interface for every sequence model in this package.

    model = SomeModel(...).fit(sequence)     # read a sequence
    model.predict_proba()                    # {symbol: probability} for the next symbol
    model.update(symbol)                     # read one more symbol
    model.bits(sequence)                     # code length of a sequence, in bits, read from scratch
    model.score(sequence)                    # bits per symbol (lower is better)
    model.generate(n, seed)                  # continue the sequence

Sequences are binary. A str of '0' and '1', a list of 0/1 ints, or bytes
(each byte is read as 8 bits, most significant first) are all accepted.
"""

from __future__ import annotations

import math
import random


def to_bits(sequence) -> list[int]:
    if isinstance(sequence, (bytes, bytearray)):
        return [(byte >> shift) & 1 for byte in sequence for shift in range(7, -1, -1)]
    if isinstance(sequence, str):
        bad = set(sequence) - {"0", "1"}
        if bad:
            raise ValueError(f"a str sequence may hold only '0' and '1'; found {sorted(bad)}. Use bytes for text.")
        return [int(ch) for ch in sequence]
    bits = [int(b) for b in sequence]
    if any(b not in (0, 1) for b in bits):
        raise ValueError("sequence values must be 0 or 1")
    return bits


class SequenceModel:
    """Base class. A subclass implements ``reset``, ``update`` and ``p_one``."""

    def reset(self) -> None:
        raise NotImplementedError

    def update(self, bit: int) -> None:
        raise NotImplementedError

    def p_one(self) -> float:
        """Probability that the next bit is 1, given everything read so far."""
        raise NotImplementedError

    # ---- shared ----------------------------------------------------------

    def fit(self, sequence=()):
        self.reset()
        for bit in to_bits(sequence):
            self.update(bit)
        return self

    def predict_proba(self) -> dict[int, float]:
        p = self.p_one()
        return {0: 1.0 - p, 1: p}

    def predict(self) -> int:
        return 1 if self.p_one() > 0.5 else 0

    def bits(self, sequence) -> float:
        """Code length of ``sequence`` under the model, starting from nothing. The model is reset."""
        self.reset()
        total = 0.0
        for bit in to_bits(sequence):
            p = self.p_one()
            p = p if bit else 1.0 - p
            total += math.inf if p <= 0.0 else -math.log2(p)
            self.update(bit)
        return total

    def score(self, sequence) -> float:
        n = len(to_bits(sequence))
        return self.bits(sequence) / n if n else 0.0

    def generate(self, n: int, seed: int = 0) -> list[int]:
        """Sample ``n`` more bits. The model reads what it writes."""
        rng = random.Random(seed)
        out = []
        for _ in range(n):
            bit = 1 if rng.random() < self.p_one() else 0
            out.append(bit)
            self.update(bit)
        return out
