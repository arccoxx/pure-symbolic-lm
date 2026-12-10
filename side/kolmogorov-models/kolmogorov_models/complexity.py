"""Kolmogorov complexity, as far as it can be computed: upper bounds by compression.

K(x), the length of the shortest program that prints x, cannot be computed.
Any compressor gives an upper bound, because "decompress this" is a program.
The bounds here are honest upper bounds and nothing more: a string a compressor
cannot shrink may still have a short description (the digits of pi do).

From the bound follow the tools Kolmogorov's idea is used for in practice:
conditional complexity, the normalised compression distance (Cilibrasi and
Vitanyi 2005) and a classifier built on it that needs no features.
"""

from __future__ import annotations

import bz2
import lzma
import zlib

COMPRESSORS = {
    "zlib": lambda b: zlib.compress(b, 9),
    "bz2": lambda b: bz2.compress(b, 9),
    "lzma": lambda b: lzma.compress(b, preset=9 | lzma.PRESET_EXTREME),
}


def _bytes(x) -> bytes:
    return x.encode("utf-8") if isinstance(x, str) else bytes(x)


def complexity(x, compressor: str = "best") -> int:
    """Upper bound on K(x) in bits. ``compressor`` is 'zlib', 'bz2', 'lzma' or 'best' (smallest of the three)."""
    data = _bytes(x)
    names = COMPRESSORS if compressor == "best" else [compressor]
    return 8 * min(len(COMPRESSORS[name](data)) for name in names)


def conditional_complexity(x, given, compressor: str = "best") -> int:
    """Rough bound on K(x | y): extra bits to describe x once y is known, as C(y + x) - C(y)."""
    return max(0, complexity(_bytes(given) + _bytes(x), compressor) - complexity(given, compressor))


def ncd(x, y, compressor: str = "best") -> float:
    """Normalised compression distance: near 0 for near-identical inputs, near 1 for unrelated ones."""
    cx, cy = complexity(x, compressor), complexity(y, compressor)
    cxy = complexity(_bytes(x) + _bytes(y), compressor)
    return (cxy - min(cx, cy)) / max(cx, cy)


def randomness_deficiency(x, compressor: str = "best") -> int:
    """Bits by which x compresses below its raw length. Zero means no regularity was found, not that none exists."""
    return max(0, 8 * len(_bytes(x)) - complexity(x, compressor))


class NCDClassifier:
    """Nearest neighbours under compression distance. No features, no training beyond storing the examples.

        NCDClassifier(k=3).fit(texts, labels).predict(new_texts)
    """

    def __init__(self, k: int = 1, compressor: str = "zlib"):
        self.k, self.compressor = k, compressor

    def fit(self, items, labels):
        self.items = [_bytes(i) for i in items]
        self.labels = list(labels)
        self.sizes = [complexity(i, self.compressor) for i in self.items]
        return self

    def _distances(self, x) -> list[float]:
        x = _bytes(x)
        cx = complexity(x, self.compressor)
        return [(complexity(x + item, self.compressor) - min(cx, size)) / max(cx, size)
                for item, size in zip(self.items, self.sizes)]

    def predict(self, items) -> list:
        out = []
        for x in items:
            nearest = sorted(zip(self._distances(x), range(len(self.labels))))[: self.k]
            votes: dict = {}
            for rank, (_d, i) in enumerate(nearest):
                votes[self.labels[i]] = votes.get(self.labels[i], 0.0) + 1.0 + 1e-6 * (self.k - rank)
            out.append(max(votes, key=votes.get))
        return out

    def score(self, items, labels) -> float:
        predicted = self.predict(items)
        return sum(p == t for p, t in zip(predicted, labels)) / len(predicted)
