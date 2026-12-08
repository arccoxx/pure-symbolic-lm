"""Mandatory MLP baseline. Not registered as a substrate.

Hashed character trigrams, one hidden layer, closed-set label classification.
Trained only on the train split. Seed 0.
"""

from __future__ import annotations

import zlib

from pslm.hal.backend import Backend, detect_backend

DIM = 64
HIDDEN = 16


def _features(text: str) -> list[float]:
    vector = [0.0] * DIM
    raw = f"^{text.lower()}$"
    for index in range(max(0, len(raw) - 2)):
        gram = raw[index : index + 3].encode("utf-8")
        vector[zlib.crc32(gram) % DIM] += 1.0
    return vector


class MLPBaseline:
    name = "mlp"

    def __init__(self, preference: str = "cpu"):
        self.backend: Backend = detect_backend("cpu" if preference == "auto" else preference)
        self.labels = ["unknown"]
        self.hidden = None
        self.out_w = None

    def parameter_count(self) -> int:
        if self.hidden is None:
            return DIM * HIDDEN + HIDDEN + HIDDEN * 1 + 1
        return DIM * HIDDEN + HIDDEN + HIDDEN * len(self.labels) + len(self.labels)

    def fit(self, rows: list[dict]) -> None:
        labels = ["unknown"]
        for row in rows:
            gold = row["gold"]
            if gold not in labels:
                labels.append(gold)
        self.labels = labels
        # Deterministic fixed hidden layer. Only the output layer is fit, by
        # counting feature/label co-occurrence. That is a linear classifier on
        # a frozen random projection, which is enough for a tiny baseline and
        # stays seed-stable without a gradient library.
        hidden = []
        state = 1
        for _ in range(HIDDEN):
            row = []
            for _dim in range(DIM):
                state = (1103515245 * state + 12345) & 0x7FFFFFFF
                row.append(1.0 if state % 2 == 0 else -1.0)
            hidden.append(row)
        self.hidden = hidden
        counts = [[0.0] * len(labels) for _ in range(HIDDEN)]
        bias = [0.0] * len(labels)
        for row in rows:
            target = labels.index(row["gold"])
            feats = _project(hidden, _features(row["input"]))
            bias[target] += 1.0
            for index, value in enumerate(feats):
                counts[index][target] += value
        self.out_w = counts
        self.out_b = bias

    def predict(self, task: str, text: str) -> str:
        del task
        if self.hidden is None or self.out_w is None:
            return "unknown"
        feats = _project(self.hidden, _features(text))
        scores = []
        for label_index in range(len(self.labels)):
            total = self.out_b[label_index]
            for hidden_index, value in enumerate(feats):
                total += value * self.out_w[hidden_index][label_index]
            scores.append(total)
        return self.labels[max(range(len(scores)), key=lambda i: (scores[i], -i))]


def _project(hidden, feats) -> list[float]:
    projected = []
    for row in hidden:
        total = 0.0
        for weight, feature in zip(row, feats):
            total += weight * feature
        projected.append(total if total > 0.0 else 0.0)
    return projected
