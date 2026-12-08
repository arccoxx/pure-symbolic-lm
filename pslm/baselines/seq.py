"""Per-task sequence decoder. Output symbols are the task inventory, not whole gold strings.

Spelling-to-sound emits the shared phoneme alphabet. Word composition emits
morpheme pieces. Lookup tasks emit a label from the train answers plus unknown.
"""

from __future__ import annotations

import zlib

FEATS = 48


def _bag(text: str) -> list[float]:
    vector = [0.0] * FEATS
    raw = f"^{text.lower()}$"
    for index in range(max(0, len(raw) - 2)):
        gram = raw[index : index + 3].encode("utf-8")
        vector[zlib.crc32(gram) % FEATS] += 1.0
    return vector


class SeqDecoder:
    def __init__(self):
        self.vocab = ["EOS", "unknown"]
        self.index = {token: i for i, token in enumerate(self.vocab)}
        self.weights: list[list[float]] | None = None

    def parameter_count(self) -> int:
        if not self.weights:
            return 0
        return len(self.weights) * len(self.weights[0])

    def fit(self, pairs: list[tuple[str, list[str]]]) -> None:
        for _text, tokens in pairs:
            for token in tokens:
                if token not in self.index:
                    self.index[token] = len(self.vocab)
                    self.vocab.append(token)
        width = 27 + FEATS + len(self.vocab) + 1
        sums = [[0.0] * width for _ in self.vocab]
        seen = [0] * len(self.vocab)
        for text, tokens in pairs:
            prev = "BOS"
            for step, token in enumerate(tokens + ["EOS"]):
                feats = self._feats(text, prev, step)
                target = self.index[token]
                seen[target] += 1
                for i, value in enumerate(feats):
                    sums[target][i] += value
                prev = token
        self.weights = []
        for index, count in enumerate(seen):
            if count == 0:
                self.weights.append([0.0] * width)
            else:
                self.weights.append([value / count for value in sums[index]])

    def decode(self, text: str, limit: int = 8, style: str = "phoneme") -> str:
        if not self.weights:
            return "unknown"
        prev = "BOS"
        produced = []
        for step in range(limit):
            feats = self._feats(text, prev, step)
            scores = [_cosine(feats, mean) for mean in self.weights]
            # Prefer a real symbol over the unused "unknown" bucket when scores tie.
            choice = max(range(len(scores)), key=lambda i: (scores[i], -i))
            token = self.vocab[choice]
            if token == "EOS" and not produced and style != "label":
                scores[choice] = -2.0
                choice = max(range(len(scores)), key=lambda i: (scores[i], -i))
                token = self.vocab[choice]
            if token == "EOS":
                break
            produced.append(token)
            prev = token
            if style == "label":
                break
        if not produced or produced == ["unknown"]:
            return "unknown"
        if style == "morph":
            parts = [token for token in produced if token != "+"]
            return "+".join(parts) if parts else "unknown"
        if style == "label":
            return produced[0]
        return " ".join(produced)

    def _feats(self, text: str, prev: str, step: int) -> list[float]:
        letters = [0.0] * 27
        if step < len(text):
            char = text[step].lower()
            if "a" <= char <= "z":
                letters[ord(char) - 97] = 1.0
        else:
            letters[26] = 1.0
        one = [0.0] * len(self.vocab)
        if prev in self.index:
            one[self.index[prev]] = 1.0
        return letters + _bag(text) + one + [1.0]


def _cosine(left: list[float], right: list[float]) -> float:
    dot = norm_l = norm_r = 0.0
    for a, b in zip(left, right):
        dot += a * b
        norm_l += a * a
        norm_r += b * b
    if norm_l <= 0.0 or norm_r <= 0.0:
        return 0.0
    return dot / ((norm_l ** 0.5) * (norm_r ** 0.5))


def split_gold(task: str, gold: str) -> list[str]:
    if task == "word-composition" and gold not in {"unknown", "contradiction"}:
        return gold.split("+")
    if task == "spelling-to-sound" and gold not in {"unknown", "contradiction"}:
        return gold.split()
    return [gold]
