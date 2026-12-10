"""Put a scrambled phrase back in order with a counted follow-table.

The model is one table: how many times word B directly followed word A in the
training phrases, with a start marker and an end marker. Nothing is learned
beyond those counts.

To order a bag of words, every ordering is scored as the sum of one score per
adjacent pair (including start -> first and last -> end), and the best total
wins. The search is exact, by dynamic programming over subsets (Held-Karp), so
a phrase of up to ``MAX_WORDS`` words gets the true best ordering under the
table, not a greedy guess.

The score of a pair is an integer number of millibits::

    1000 * log2( (count(A, B) + k * p(B)) / (count(A) + k) )

where ``p(B)`` is B's share of all training words and ``k`` is 1/2. A pair
never seen in training falls back to how common B is. The bag is sorted
alphabetically before the search, and ties keep the earlier ordering, so the
answer never depends on the order the words arrived in.
"""

from __future__ import annotations

import math
import re
from collections import Counter

START = "<s>"
END = "</s>"
MAX_WORDS = 10
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BigramTable:
    def __init__(self):
        self.pair: Counter = Counter()
        self.first: Counter = Counter()
        self.unigram: Counter = Counter()
        self.total = 0
        self.phrases = 0

    @classmethod
    def from_phrases(cls, phrases) -> BigramTable:
        table = cls()
        for phrase in phrases:
            words = phrase if isinstance(phrase, list) else tokenize(phrase)
            if not words:
                continue
            table.phrases += 1
            chain = [START] + list(words) + [END]
            for left, right in zip(chain, chain[1:]):
                table.pair[(left, right)] += 1
                table.first[left] += 1
                table.unigram[right] += 1
                table.total += 1
        return table

    def entries(self) -> int:
        return len(self.pair)

    def count(self, left: str, right: str) -> int:
        return self.pair.get((left, right), 0)

    def share(self, word: str) -> float:
        """How common ``word`` is among all training words, never zero."""
        return (self.unigram.get(word, 0) + 1) / (self.total + len(self.unigram) + 1)

    def prob(self, left: str, right: str) -> float:
        """Estimated chance that ``right`` follows ``left``. Unseen pairs fall back to ``share``."""
        return (self.pair.get((left, right), 0) + 0.5 * self.share(right)) / (self.first.get(left, 0) + 0.5)

    def score(self, left: str, right: str) -> int:
        """Millibits. Higher is better. Always finite."""
        return int(round(1000.0 * math.log2(self.prob(left, right))))


def unscramble(table: BigramTable, words) -> list[str]:
    """Best ordering of ``words`` under ``table``. Exact for up to ``MAX_WORDS`` words."""
    bag = sorted(words)
    n = len(bag)
    if n == 0:
        return []
    if n > MAX_WORDS:
        raise ValueError(f"at most {MAX_WORDS} words; got {n}")
    step = [[table.score(bag[i], bag[j]) if i != j else 0 for j in range(n)] for i in range(n)]
    start = [table.score(START, bag[j]) for j in range(n)]
    finish = [table.score(bag[i], END) for i in range(n)]
    size = 1 << n
    none = None
    best = [[none] * n for _ in range(size)]
    back = [[-1] * n for _ in range(size)]
    for j in range(n):
        best[1 << j][j] = start[j]
    for mask in range(1, size):
        row = best[mask]
        for last in range(n):
            here = row[last]
            if here is none:
                continue
            for nxt in range(n):
                bit = 1 << nxt
                if mask & bit:
                    continue
                value = here + step[last][nxt]
                slot = best[mask | bit]
                if slot[nxt] is none or value > slot[nxt]:
                    slot[nxt] = value
                    back[mask | bit][nxt] = last
    full = size - 1
    top, last = none, 0
    for j in range(n):
        value = best[full][j] + finish[j]
        if top is none or value > top:
            top, last = value, j
    order = []
    mask = full
    while last != -1:
        order.append(bag[last])
        previous = back[mask][last]
        mask ^= 1 << last
        last = previous
    order.reverse()
    return order


def explain(table: BigramTable, ordered) -> list[dict]:
    """The pairs an ordering is made of, with the training count behind each."""
    chain = [START] + list(ordered) + [END]
    return [
        {"count": table.count(a, b), "left": a, "right": b, "score": table.score(a, b)}
        for a, b in zip(chain, chain[1:])
    ]
