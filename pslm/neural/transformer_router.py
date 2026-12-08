"""Small attention router over symbolic candidates.

The bag-of-phonemes ranker used by the other substrates does not see the
spelling. Its constant feature outweighs the phoneme features, so a shorter
alternate beats a longer winning rule (`tough` -> `T AW` instead of `T AH F`).

This router refuses that move. It returns the core answer unless two rules at
the first branch consume the same number of letters. Only those tied
pronunciations, plus `unknown` when the core abstained, are legal outputs.
"""

from __future__ import annotations

import math

from pslm.bench.scoring import similarity
from pslm.hal.backend import Backend, matmul

WIDTH = 8


def length_tie_candidates(rules, text: str) -> list[str] | None:
    """Pronunciations of equal-span rules at the first branch.

    None means the winning rule is strictly longer than every other match, or
    there is no branch. Those cases are confident: the caller must keep the
    core answer.
    """
    normalized = rules.normalize(text)
    index = 1
    while index < len(normalized):
        if normalized[index] == " ":
            index += 1
            continue
        matches = rules.matching(normalized, index, limit=8)
        if len(matches) > 1:
            span = matches[0]["n"]
            tied = [choice for choice, rule in enumerate(matches) if rule["n"] == span]
            if len(tied) < 2:
                return None
            found: list[str] = []
            for choice in tied:
                if choice == 0:
                    alt = rules._greedy(normalized)[0]
                else:
                    alt = rules._greedy(normalized, force=(index, choice))[0]
                if alt not in found:
                    found.append(alt)
            return found if len(found) >= 2 else None
        if not matches:
            index += 1
            continue
        index += matches[0]["n"]
    return None


def _softmax(values: list[float]) -> list[float]:
    peak = max(values) if values else 0.0
    shifted = [math.exp(value - peak) for value in values]
    total = sum(shifted) or 1.0
    return [item / total for item in shifted]


def _mean(rows: list[list[float]]) -> list[float]:
    width = len(rows[0])
    return [sum(row[col] for row in rows) / len(rows) for col in range(width)]


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class TransformerRouter:
    """One self-attention pass over letters, then cross-attention from the candidate."""

    name = "transformer"
    learned = True
    routes_candidates = True

    def __init__(self, backend: Backend):
        self.backend = backend
        self.rules = None
        self.fitted = False
        self.margin = 0.0
        self.last_decision = "unfitted"
        self.char_embed = {chr(code): _unit(code, WIDTH) for code in range(128)}
        self.phon_embed: dict[str, list[float]] = {}
        self.head = _unit(99, WIDTH)
        self._refresh_phon("unknown")

    def parameter_count(self) -> int:
        return (len(self.char_embed) * WIDTH) + (len(self.phon_embed) * WIDTH) + WIDTH

    def _refresh_phon(self, token: str) -> list[float]:
        if token not in self.phon_embed:
            self.phon_embed[token] = _unit(sum(ord(ch) for ch in token) + 17, WIDTH)
        return self.phon_embed[token]

    def _letters(self, word: str) -> list[list[float]]:
        chars = [ch for ch in word.lower() if ord(ch) < 128]
        if not chars:
            chars = [" "]
        return [self.char_embed[ch] for ch in chars]

    def _attend(self, queries: list[list[float]], keys: list[list[float]]) -> list[list[float]]:
        scale = 1.0 / math.sqrt(WIDTH)
        scores = matmul(queries, [list(col) for col in zip(*keys)], self.backend)
        weights = [[value * scale for value in row] for row in scores]
        weights = [_softmax(row) for row in weights]
        return matmul(weights, keys, self.backend)

    def _mixed(self, word: str, pronunciation: str) -> list[float]:
        letters = self._attend(self._letters(word), self._letters(word))
        tokens = pronunciation.split() or ["unknown"]
        query = _mean([self._refresh_phon(token) for token in tokens])
        context = self._attend([query], letters)[0]
        return [0.5 * (left + right) for left, right in zip(query, context)]

    def score(self, word: str, pronunciation: str) -> float:
        return _dot(self._mixed(word, pronunciation), self.head)

    def fit(self, engine, rows: list[dict]) -> int:
        self.rules = engine.rules
        examples = []
        for row in rows:
            if row.get("task") != "spelling-to-sound":
                continue
            options = length_tie_candidates(self.rules, row["input"])
            if not options:
                continue
            core = engine.answer(row["task"], row["input"])
            if core["status"] != "ok":
                continue
            primary = core["output"]
            if primary not in options:
                options = [primary] + [item for item in options if item != primary]
            best = max(options, key=lambda item: similarity(item, row["gold"]))
            examples.append((row["input"], primary, options, best, row["gold"]))
            for option in options:
                for token in option.split():
                    self._refresh_phon(token)
        for _ in range(8):
            for word, primary, options, best, _gold in examples:
                if best == primary:
                    continue
                good = self._mixed(word, best)
                bad = self._mixed(word, primary)
                if _dot(good, self.head) >= _dot(bad, self.head) + 0.05:
                    continue
                for index in range(WIDTH):
                    self.head[index] += 0.08 * (good[index] - bad[index])
                for token in best.split():
                    vec = self.phon_embed[token]
                    for index in range(WIDTH):
                        vec[index] += 0.04 * self.head[index]
                for token in primary.split():
                    vec = self.phon_embed[token]
                    for index in range(WIDTH):
                        vec[index] -= 0.02 * self.head[index]
        bad_gaps = []
        for word, primary, options, _best, gold in examples:
            scored = sorted(options, key=lambda item: self.score(word, item), reverse=True)
            if scored[0] == primary:
                continue
            gap = self.score(word, scored[0]) - self.score(word, primary)
            primary_sim = similarity(primary, gold)
            alt_sim = similarity(scored[0], gold)
            if alt_sim <= primary_sim:
                bad_gaps.append(gap)
        self.margin = (max(bad_gaps) + 1e-4) if bad_gaps else 0.0
        self.fitted = True
        self.last_decision = "fitted"
        return len(examples)

    def route(self, core: dict) -> str:
        allowed = []
        for item in list(core.get("candidates") or []) + [core.get("output", "unknown")]:
            if item and item not in allowed:
                allowed.append(item)
        if not allowed:
            allowed = ["unknown"]
        output = core.get("output", "unknown")
        if output not in allowed:
            output = allowed[0]
        if core.get("status") != "ok":
            self.last_decision = "abstain"
            return output
        candidates = [item for item in core.get("candidates") or [] if item != "unknown"]
        if len(candidates) <= 1 or core.get("task") != "spelling-to-sound" or self.rules is None:
            self.last_decision = "confident"
            return output
        tied = length_tie_candidates(self.rules, core.get("input", ""))
        if not tied or len(tied) < 2:
            self.last_decision = "confident"
            return output
        legal = [item for item in tied if item in allowed]
        if len(legal) < 2 or not self.fitted:
            self.last_decision = "confident"
            return output
        ranked = sorted(legal, key=lambda item: self.score(core["input"], item), reverse=True)
        gap = self.score(core["input"], ranked[0]) - self.score(core["input"], output)
        if ranked[0] != output and gap > self.margin:
            self.last_decision = "tie"
            return ranked[0]
        self.last_decision = "tie-defer"
        return output


def _unit(seed: int, width: int) -> list[float]:
    value = seed % 997
    row = []
    for _ in range(width):
        value = (value * 1103515245 + 12345) % 2**31
        row.append(((value % 1000) / 1000.0) - 0.5)
    return row
