"""Shared scoring. Exact match, plus token edit similarity for partial credit."""

from __future__ import annotations


def tokens(text: str) -> list[str]:
    if text in {"unknown", "contradiction"}:
        return [text]
    return [part for part in text.split() if part]


def levenshtein(left: list[str], right: list[str]) -> int:
    if left == right:
        return 0
    previous = list(range(len(right) + 1))
    for i, item in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            insert = current[-1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (item != other)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def similarity(predicted: str, gold: str) -> float:
    if predicted == gold:
        return 1.0
    if predicted in {"unknown", "contradiction"} or gold in {"unknown", "contradiction"}:
        return 0.0
    a = tokens(predicted)
    b = tokens(gold)
    if not a and not b:
        return 1.0
    dist = levenshtein(a, b)
    return 1.0 - dist / max(len(a), len(b), 1)
