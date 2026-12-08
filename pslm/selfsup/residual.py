"""Signed residual for next-symbol prediction.

The signed residual at one position is:

- 0 when the predicted symbol is the actual next symbol
- +1 when there is no prediction, or the predicted symbol sorts after the
  actual symbol in UTF-8 byte order
- -1 when the predicted symbol sorts before the actual symbol

The fitting statistic is the sum of the absolute values. That sum is a
non-negative integer, and it equals the number of positions the table misses.
An adjustment is accepted only when the sum strictly decreases.
"""

from __future__ import annotations


def signed_residual(predicted: str | None, actual: str) -> int:
    if predicted == actual:
        return 0
    if predicted is None:
        return 1
    if predicted.encode("utf-8") > actual.encode("utf-8"):
        return 1
    return -1


def magnitude(signed: int) -> int:
    return abs(signed)
