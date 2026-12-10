"""A three-word follow-model with Bayesian back-off, and an exact search for it.

The estimate is the posterior mean under a hierarchical Dirichlet prior, which
is a Bayesian mixture of a three-word, a two-word and a one-word model:

    P(c | a, b) = ( count(a, b, c) + strength * P(c | b) ) / ( count(a, b) + strength )

``P(c | b)`` comes from the two-word table (which itself falls back to how
common ``c`` is). When the pair ``a b`` was never seen, the estimate is
exactly the two-word one. When it was seen often, the three-word count takes
over. ``strength`` says how many observations the prior is worth.

Only triples whose three words are all in ``vocabulary`` are counted, because
a search over a bag of words never asks about any other triple. That keeps
the table small without changing any answer.
"""

from __future__ import annotations

import math
from collections import Counter

from pslm.order.table import END, MAX_WORDS, START


class TrigramModel:
    def __init__(self, bigram, strength: float = 1.0):
        self.bigram = bigram
        self.strength = strength
        self.triple: Counter = Counter()
        self.context: Counter = Counter()
        self._cache: dict[tuple[str, str, str], int] = {}

    def add(self, words, vocabulary) -> None:
        """Count the triples of one phrase. ``vocabulary`` is a set of words worth keeping."""
        chain = [START] + list(words) + [END]
        for a, b, c in zip(chain, chain[1:], chain[2:]):
            if a in vocabulary and b in vocabulary:
                self.context[(a, b)] += 1
                if c in vocabulary:
                    self.triple[(a, b, c)] += 1

    def entries(self) -> int:
        return len(self.triple)

    def prob(self, a: str, b: str, c: str) -> float:
        seen = self.context.get((a, b), 0)
        lower = self.bigram.prob(b, c)
        if not seen:
            return lower
        return (self.triple.get((a, b, c), 0) + self.strength * lower) / (seen + self.strength)

    def score(self, a: str, b: str, c: str) -> int:
        key = (a, b, c)
        cached = self._cache.get(key)
        if cached is None:
            cached = int(round(1000.0 * math.log2(self.prob(a, b, c))))
            self._cache[key] = cached
        return cached

    def total(self, ordered) -> int:
        """Score of one complete ordering, in millibits."""
        words = list(ordered)
        if not words:
            return 0
        value = self.bigram.score(START, words[0])
        chain = [START] + words + [END]
        for a, b, c in zip(chain, chain[1:], chain[2:]):
            value += self.score(a, b, c)
        return value


def unscramble3(model: TrigramModel, words) -> list[str]:
    """Best ordering of ``words`` under ``model``. Exact, by dynamic programming over (set, last two)."""
    bag = sorted(words)
    n = len(bag)
    if n == 0:
        return []
    if n == 1:
        return bag
    if n > MAX_WORDS:
        raise ValueError(f"at most {MAX_WORDS} words; got {n}")
    first = [model.bigram.score(START, w) for w in bag]
    second = [[model.score(START, bag[i], bag[j]) if i != j else 0 for j in range(n)] for i in range(n)]
    step = [[[model.score(bag[i], bag[j], bag[k]) if len({i, j, k}) == 3 else 0 for k in range(n)]
             for j in range(n)] for i in range(n)]
    finish = [[model.score(bag[i], bag[j], END) if i != j else 0 for j in range(n)] for i in range(n)]
    # best[mask] maps (previous, last) -> (score, back-pointer to the word before previous)
    best: list[dict] = [dict() for _ in range(1 << n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                best[(1 << i) | (1 << j)][(i, j)] = (first[i] + second[i][j], -1)
    for mask in range(1, 1 << n):
        states = best[mask]
        if not states:
            continue
        for (prev, last), (value, _back) in states.items():
            row = step[prev][last]
            for nxt in range(n):
                bit = 1 << nxt
                if mask & bit:
                    continue
                candidate = value + row[nxt]
                target = best[mask | bit]
                key = (last, nxt)
                held = target.get(key)
                if held is None or candidate > held[0]:
                    target[key] = (candidate, prev)
    full = (1 << n) - 1
    top, state = None, None
    for (prev, last), (value, _back) in sorted(best[full].items()):
        candidate = value + finish[prev][last]
        if top is None or candidate > top:
            top, state = candidate, (prev, last)
    order = []
    mask = full
    prev, last = state
    while True:
        order.append(bag[last])
        back = best[mask][(prev, last)][1]
        mask ^= 1 << last
        if back == -1:
            order.append(bag[prev])
            break
        prev, last = back, prev
    order.reverse()
    return order
