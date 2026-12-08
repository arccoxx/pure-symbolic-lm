"""Rank legal core candidates. Never synthesizes a string the core did not offer."""

from __future__ import annotations

from pslm.bench.scoring import similarity


def candidate_features(output: str, width: int = 8) -> list[float]:
    vector = [0.0] * width
    parts = output.split()
    vector[0] = len(parts) / 8.0
    for part in parts:
        slot = 1 + (sum(ord(char) for char in part) % (width - 2))
        vector[slot] += 1.0
    vector[-1] = 1.0
    return vector


class Ranker:
    def __init__(self, width: int = 8):
        self.width = width
        self.weights = [0.0] * width
        self.fitted = False

    def score(self, feats: list[float]) -> float:
        return sum(weight * value for weight, value in zip(self.weights, feats))

    def fit(self, rows: list[tuple[list[float], float]]) -> None:
        if not rows:
            return
        width = len(rows[0][0])
        self.width = width
        gram = [[0.0] * width for _ in range(width)]
        target = [0.0] * width
        for feats, label in rows:
            for i in range(width):
                target[i] += feats[i] * label
                for j in range(width):
                    gram[i][j] += feats[i] * feats[j]
        for i in range(width):
            gram[i][i] += 0.05
        self.weights = _solve(gram, target)
        self.fitted = True

    def choose(self, candidates: list[str], trace_bias: float = 0.0, core=None) -> str:
        if not candidates:
            return "unknown"
        if not self.fitted or len(candidates) == 1:
            return candidates[0]
        best = 0
        best_score = None
        for index, candidate in enumerate(candidates):
            score = self.score(candidate_features(candidate)) + (trace_bias if index == 0 else 0.0)
            if best_score is None or score > best_score:
                best = index
                best_score = score
        return candidates[best]


def fit_ranker(ranker: Ranker, candidates_for, rows: list[dict]) -> int:
    """Train the ranker to prefer the candidate closest to the gold pronunciation."""
    pairs: list[tuple[list[float], float]] = []
    for row in rows:
        if row.get("task") != "spelling-to-sound":
            continue
        candidates = candidates_for(row["input"])
        if len(candidates) < 2:
            continue
        qualities = [similarity(candidate, row["gold"]) for candidate in candidates]
        best = max(qualities)
        for candidate, quality in zip(candidates, qualities):
            pairs.append((candidate_features(candidate), 1.0 if quality == best else 0.0))
    ranker.fit(pairs)
    return len(pairs)


def _solve(matrix: list[list[float]], target: list[float]) -> list[float]:
    size = len(target)
    aug = [row[:] + [target[index]] for index, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-12:
            continue
        scale = aug[col][col]
        for col2 in range(col, size + 1):
            aug[col][col2] /= scale
        for row in range(size):
            if row == col:
                continue
            factor = aug[row][col]
            for col2 in range(col, size + 1):
                aug[row][col2] -= factor * aug[col][col2]
    return [aug[index][size] for index in range(size)]
