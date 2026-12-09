"""Aligned back-off table: a learned spelling-to-sound baseline with no network.

This is the classical data-driven method (table lookup with back-off over an
aligned lexicon, in the line of Daelemans and van den Bosch's IB1-style
grapheme-to-phoneme work). It is here as the honest comparison for the
hand-written NRL rules: same task, but the rules are counted from a lexicon.

Two steps, standard library only, deterministic:

1. Align. Every letter emits a chunk of 0, 1, or 2 phonemes, left to right.
   Chunk probabilities per letter are fit by expectation-maximisation
   (forward-backward). The best alignment of each word is then read off.
2. Count. For each letter, the chunk it emitted is counted under several
   context windows around that letter. To pronounce a new word, each letter
   takes the most frequent chunk for the widest window that was seen.

Every decision can be traced to a window and a count, so it stays auditable
in the same sense as the core. It is still a learned model: the table is
fit on a lexicon, and the lexicon must not contain the test words.
"""

from __future__ import annotations

from collections import defaultdict

MAX_CHUNK = 2
PAD = "_"
# (letters to the left, letters to the right), widest first.
WINDOWS = ((4, 4), (3, 3), (2, 3), (2, 2), (1, 2), (1, 1), (0, 1), (0, 0))
FLOOR = 1e-6


def _chunks(phones: list[str], end: int):
    """Chunks that could end at phoneme index ``end`` (exclusive)."""
    for size in range(0, MAX_CHUNK + 1):
        if end - size >= 0:
            yield size, " ".join(phones[end - size : end])


class AlignedBackoff:
    name = "aligned_backoff"

    def __init__(self, em_iterations: int = 6):
        self.em_iterations = em_iterations
        self.prob: dict[str, dict[str, float]] = {}
        self.tables: list[dict[str, str]] = [dict() for _ in WINDOWS]
        self.counts: list[dict[str, int]] = [dict() for _ in WINDOWS]
        self.trained_words = 0
        self.unalignable = 0

    # ---- alignment -----------------------------------------------------

    def _p(self, letter: str, chunk: str) -> float:
        row = self.prob.get(letter)
        if row is None:
            return 1.0
        return row.get(chunk, FLOOR)

    def _forward(self, letters: str, phones: list[str]) -> list[list[float]]:
        n, m = len(letters), len(phones)
        alpha = [[0.0] * (m + 1) for _ in range(n + 1)]
        alpha[0][0] = 1.0
        for i in range(1, n + 1):
            letter = letters[i - 1]
            row, prev = alpha[i], alpha[i - 1]
            total = 0.0
            for j in range(0, m + 1):
                value = 0.0
                for size, chunk in _chunks(phones, j):
                    before = prev[j - size]
                    if before:
                        value += before * self._p(letter, chunk)
                row[j] = value
                total += value
            if total:  # rescale each row so long words do not underflow
                for j in range(m + 1):
                    row[j] /= total
        return alpha

    def _backward(self, letters: str, phones: list[str]) -> list[list[float]]:
        n, m = len(letters), len(phones)
        beta = [[0.0] * (m + 1) for _ in range(n + 1)]
        beta[n][m] = 1.0
        for i in range(n - 1, -1, -1):
            letter = letters[i]
            row, nxt = beta[i], beta[i + 1]
            total = 0.0
            for j in range(0, m + 1):
                value = 0.0
                for size in range(0, MAX_CHUNK + 1):
                    if j + size <= m and nxt[j + size]:
                        value += self._p(letter, " ".join(phones[j : j + size])) * nxt[j + size]
                row[j] = value
                total += value
            if total:
                for j in range(m + 1):
                    row[j] /= total
        return beta

    def _expect(self, letters: str, phones: list[str], counts) -> bool:
        n, m = len(letters), len(phones)
        if m > MAX_CHUNK * n:
            return False
        alpha = self._forward(letters, phones)
        if not alpha[n][m]:
            return False
        beta = self._backward(letters, phones)
        for i in range(1, n + 1):
            letter = letters[i - 1]
            weights = []
            for j in range(0, m + 1):
                if not beta[i][j]:
                    continue
                for size, chunk in _chunks(phones, j):
                    before = alpha[i - 1][j - size]
                    if before:
                        weights.append((chunk, before * self._p(letter, chunk) * beta[i][j]))
            norm = sum(weight for _chunk, weight in weights)
            if not norm:
                return False
            bucket = counts[letter]
            for chunk, weight in weights:
                bucket[chunk] += weight / norm
        return True

    def align(self, letters: str, phones: list[str]) -> list[str] | None:
        """Best single alignment: one chunk per letter, or None."""
        n, m = len(letters), len(phones)
        if m > MAX_CHUNK * n:
            return None
        best = [[0.0] * (m + 1) for _ in range(n + 1)]
        back = [[-1] * (m + 1) for _ in range(n + 1)]
        best[0][0] = 1.0
        for i in range(1, n + 1):
            letter = letters[i - 1]
            top = 0.0
            for j in range(0, m + 1):
                for size, chunk in _chunks(phones, j):
                    before = best[i - 1][j - size]
                    if not before:
                        continue
                    score = before * self._p(letter, chunk)
                    if score > best[i][j]:
                        best[i][j] = score
                        back[i][j] = size
                top = max(top, best[i][j])
            if top:
                for j in range(m + 1):
                    best[i][j] /= top
        if back[n][m] < 0:
            return None
        out = []
        j = m
        for i in range(n, 0, -1):
            size = back[i][j]
            out.append(" ".join(phones[j - size : j]))
            j -= size
        out.reverse()
        return out

    # ---- training and prediction ----------------------------------------

    @staticmethod
    def _keys(letters: str, index: int):
        padded = PAD * 4 + letters + PAD * 4
        centre = index + 4
        for left, right in WINDOWS:
            yield padded[centre - left : centre] + "|" + padded[centre] + "|" + padded[centre + 1 : centre + 1 + right]

    def fit(self, lexicon: dict[str, str]) -> None:
        """``lexicon`` maps a lowercase word to its space-separated phonemes."""
        pairs = [(word, pron.split()) for word, pron in sorted(lexicon.items()) if word and pron]
        self.prob = {}
        for _ in range(self.em_iterations):
            counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            for letters, phones in pairs:
                self._expect(letters, phones, counts)
            self.prob = {
                letter: {chunk: weight / sum(bucket.values()) for chunk, weight in bucket.items()}
                for letter, bucket in counts.items()
            }
        tallies: list[dict[str, dict[str, int]]] = [defaultdict(lambda: defaultdict(int)) for _ in WINDOWS]
        self.trained_words = 0
        self.unalignable = 0
        for letters, phones in pairs:
            chunks = self.align(letters, phones)
            if chunks is None:
                self.unalignable += 1
                continue
            self.trained_words += 1
            for index, chunk in enumerate(chunks):
                for level, key in enumerate(self._keys(letters, index)):
                    tallies[level][key][chunk] += 1
        self.tables = []
        self.counts = []
        for level in tallies:
            table, seen = {}, {}
            for key, bucket in level.items():
                # Most frequent chunk; ties go to the alphabetically first.
                chunk, count = min(bucket.items(), key=lambda item: (-item[1], item[0]))
                table[key] = chunk
                seen[key] = count
            self.tables.append(table)
            self.counts.append(seen)

    def trace(self, text: str) -> list[dict]:
        letters = "".join(ch for ch in text.strip().lower() if ch.isalpha())
        steps = []
        for index, letter in enumerate(letters):
            for level, key in enumerate(self._keys(letters, index)):
                if key in self.tables[level]:
                    steps.append(
                        {
                            "chunk": self.tables[level][key],
                            "count": self.counts[level][key],
                            "letter": letter,
                            "window": key,
                        }
                    )
                    break
            else:
                steps.append({"chunk": None, "count": 0, "letter": letter, "window": None})
        return steps

    def predict(self, task: str, text: str) -> str:
        if task != "spelling-to-sound":
            return "unknown"
        steps = self.trace(text)
        if not steps or any(step["chunk"] is None for step in steps):
            return "unknown"
        return " ".join(step["chunk"] for step in steps if step["chunk"])

    def parameter_count(self) -> int:
        """Table entries. Each is one window pattern and its chunk."""
        return sum(len(table) for table in self.tables)

    def table_bytes(self) -> int:
        return sum(len(key.encode()) + len(chunk.encode()) + 2 for table in self.tables for key, chunk in table.items())
