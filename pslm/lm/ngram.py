"""Next-word prediction by counting, with Witten-Bell back-off.

The model is a table: how often each word followed each history of up to
``order - 1`` words. The estimate blends long and short histories:

    P(w | h) = ( count(h, w) + T(h) * P(w | shorter h) ) / ( count(h) + T(h) )

``T(h)`` is how many different words were seen after ``h``. A history seen
often, always followed by the same few words, trusts its own counts. A
history seen once leans on the shorter one. Plain Witten-Bell has nothing to
tune. ``caution`` multiplies ``T(h)`` for histories of one word or more; above
1 it makes the model slower to trust a long history.

Three things come out of one table:

- ``bits(words)``: how surprised the model is by a text, in bits. Lower is
  better. This is the honest score for a text model, because it needs no
  judge: it is the size the text would compress to under the model.
- ``sample(...)``: generate text, one word at a time.
- ``explain(words)``: for each word, its probability and how long a history
  was actually found in training.

Words seen fewer than ``min_count`` times in training become ``<unk>``.
"""

from __future__ import annotations

import math
from collections import Counter

BOS, EOS, UNK = 0, 1, 2
_PACK = 1 << 24          # a history's total count sits above this, its distinct-word count below
_NAMES = ["<s>", "</s>", "<unk>"]


class WordModel:
    def __init__(self, order: int = 3, min_count: int = 2, caution: float = 1.0):
        if order < 1:
            raise ValueError("order must be at least 1")
        if caution <= 0:
            raise ValueError("caution must be positive")
        self.order = order
        self.min_count = min_count
        # caution multiplies T(h). 1 is plain Witten-Bell. Above 1, a history has to be seen
        # more often before its own counts are trusted over the shorter history's.
        self.caution = caution
        self.words: list[str] = list(_NAMES)
        self.index: dict[str, int] = {name: i for i, name in enumerate(_NAMES)}
        self.context: list[dict[int, int]] = []
        self.count: list[dict[int, int]] = []
        self.follow: list[dict[int, list[int]]] = []
        self.tokens = 0
        self.sentences = 0
        self._base = 4

    # ---- training --------------------------------------------------------

    def fit(self, sentences) -> None:
        """``sentences`` is a list of word lists. It is read twice."""
        tally: Counter = Counter()
        for sentence in sentences:
            tally.update(sentence)
        for word in sorted(tally):
            if tally[word] >= self.min_count and word not in self.index:
                self.index[word] = len(self.words)
                self.words.append(word)
        self._base = len(self.words) + 1
        self.context = [dict() for _ in range(self.order)]
        self.count = [dict() for _ in range(self.order)]
        index, base, order = self.index, self._base, self.order
        self.tokens = self.sentences = 0
        for sentence in sentences:
            ids = [BOS] * (order - 1) + [index.get(w, UNK) for w in sentence] + [EOS]
            self.sentences += 1
            self.tokens += len(sentence) + 1
            for position in range(order - 1, len(ids)):
                word = ids[position]
                key = 0
                for k in range(order):
                    if k:
                        # extend the history one word further back
                        key += (ids[position - k] + 1) * (base ** (k - 1))
                    pair = key * base + word
                    counts = self.count[k]
                    seen = counts.get(pair, 0)
                    counts[pair] = seen + 1
                    # total and distinct are packed into one integer to keep the table small
                    self.context[k][key] = self.context[k].get(key, 0) + _PACK + (0 if seen else 1)
        self.follow = []

    def entries(self) -> int:
        return sum(len(table) for table in self.count)

    def ids(self, words) -> list[int]:
        return [self.index.get(w, UNK) for w in words]

    def _key(self, history, k: int) -> int:
        """Key for the last ``k`` words of ``history`` (most recent word is the lowest digit)."""
        key = 0
        for back in range(1, k + 1):
            key += (history[-back] + 1) * (self._base ** (back - 1))
        return key

    # ---- estimate --------------------------------------------------------

    def prob(self, history, word: int) -> tuple[float, int]:
        """``(P(word | history), longest history length found)``. ``history`` is a list of ids."""
        value = 1.0 / (len(self.words) - 1)          # uniform over everything except <s>
        used = -1
        limit = min(self.order - 1, len(history))
        for k in range(limit + 1):
            key = self._key(history, k)
            entry = self.context[k].get(key)
            if entry is None:
                break
            total, distinct = divmod(entry, _PACK)
            weight = distinct * self.caution if k else distinct
            value = (self.count[k].get(key * self._base + word, 0) + weight * value) / (total + weight)
            used = k
        return value, used

    def bits(self, words) -> float:
        """Total surprise of one sentence, end marker included."""
        history = [BOS] * (self.order - 1)
        total = 0.0
        for word in self.ids(words) + [EOS]:
            total -= math.log2(self.prob(history, word)[0])
            history.append(word)
        return total

    def explain(self, words) -> list[dict]:
        history = [BOS] * (self.order - 1)
        rows = []
        for raw, word in zip(list(words) + ["</s>"], self.ids(words) + [EOS]):
            value, used = self.prob(history, word)
            rows.append({"bits": round(-math.log2(value), 3), "history_used": used, "word": raw,
                         "known": word != UNK})
            history.append(word)
        return rows

    # ---- generation ------------------------------------------------------

    def _build_follow(self) -> None:
        """For each history, the words seen after it. Built once, on first use."""
        self.follow = [dict() for _ in range(self.order)]
        base = self._base
        for k in range(self.order):
            table = self.follow[k]
            for pair, count in self.count[k].items():
                key, word = divmod(pair, base)
                table.setdefault(key, []).append(word)
            for words in table.values():
                words.sort()

    def next_distribution(self, history) -> list[tuple[int, float]]:
        """Every word seen after the longest matching history, with its blended probability."""
        if not self.follow:
            self._build_follow()
        limit = min(self.order - 1, len(history))
        for k in range(limit, -1, -1):
            candidates = self.follow[k].get(self._key(history, k))
            if candidates:
                return [(w, self.prob(history, w)[0]) for w in candidates if w not in (BOS, UNK)]
        return [(EOS, 1.0)]

    def sample(self, rng, prompt=(), max_words: int = 30, temperature: float = 1.0) -> list[str]:
        """Generate a continuation of ``prompt``. ``rng`` is a ``random.Random``."""
        history = [BOS] * (self.order - 1) + self.ids(prompt)
        out = list(prompt)
        for _ in range(max_words):
            options = self.next_distribution(history)
            if not options:
                break
            weights = [p ** (1.0 / temperature) for _w, p in options]
            pick = rng.random() * sum(weights)
            chosen = options[-1][0]
            for (word, _p), weight in zip(options, weights):
                pick -= weight
                if pick <= 0:
                    chosen = word
                    break
            if chosen == EOS:
                break
            out.append(self.words[chosen])
            history.append(chosen)
        return out
