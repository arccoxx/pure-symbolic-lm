"""Context-tree weighting: an exact Bayesian mixture over every tree model, in linear time.

A tree model predicts the next bit from the last few bits, using a longer
history in some situations and a shorter one in others. With histories up to
depth D there are more than 2^(2^(D-1)) such trees. Context-tree weighting
(Willems, Shtarkov, Tjalkens, 1995) is the Bayesian mixture of all of them,
each weighted by 2 to the minus the bits needed to describe its shape, which
is the Solomonoff recipe applied to this class.

The sum is never written out. At each node

    P_weighted = 1/2 * P_local  +  1/2 * P_weighted(child 0) * P_weighted(child 1)

and the root's value is the whole mixture. Each new bit touches D + 1 nodes.
So a sum over an astronomically large model class is computed exactly, because
the class has structure the recursion can use. That is the honest form of
"synthesise the answer instead of computing every case". It works for this
class. It does not extend to all programs.

Guarantee: for data from any tree source of depth at most D, the code length
is within (description bits of that tree) + (1/2 log2 n + 1 per leaf) of the
best that tree could do knowing its own parameters.
"""

from __future__ import annotations

import math

from .base import SequenceModel

_LOG_HALF = math.log(0.5)


def _log_add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


class ContextTreeWeighting(SequenceModel):
    def __init__(self, depth: int = 8):
        if depth < 0:
            raise ValueError("depth must be 0 or more")
        self.depth = depth
        self.reset()

    def reset(self) -> None:
        # node key: tuple of context bits, most recent first. value: [zeros, ones, log P_local, log P_weighted]
        self.nodes: dict[tuple, list] = {}
        self.history: list[int] = [0] * self.depth
        self.length = 0

    def _path(self) -> list[tuple]:
        recent = tuple(reversed(self.history[-self.depth:])) if self.depth else ()
        return [recent[:k] for k in range(self.depth, -1, -1)]      # leaf first, root last

    def _apply(self, bit: int, commit: bool) -> float:
        """Add ``bit`` along the current path. Returns the root's new log P_weighted."""
        path = self._path()
        below = None                      # log P_weighted of the child on the path, after the update
        saved = []
        for key in path:
            node = self.nodes.get(key)
            if node is None:
                node = [0, 0, 0.0, 0.0]
                self.nodes[key] = node
            if not commit:
                saved.append((key, list(node)))
            zeros, ones = node[0], node[1]
            node[2] += math.log(((ones if bit else zeros) + 0.5) / (zeros + ones + 1.0))
            node[bit] += 1
            if len(key) == self.depth:
                node[3] = node[2]
            else:
                other = self.nodes.get(key + (1 - self._bit_at(len(key)),))
                other_w = other[3] if other is not None else 0.0
                node[3] = _log_add(_LOG_HALF + node[2], _LOG_HALF + below + other_w)
            below = node[3]
        if not commit:
            for key, values in saved:
                if values[0] == 0 and values[1] == 0:
                    del self.nodes[key]
                else:
                    self.nodes[key][:] = values
        return below

    def _bit_at(self, k: int) -> int:
        """The context bit that selects a child of a depth-k node: the (k+1)-th most recent bit."""
        return self.history[-(k + 1)]

    def log_probability(self) -> float:
        """Natural log of the mixture probability of everything read so far."""
        root = self.nodes.get(())
        return root[3] if root is not None else 0.0

    def p_one(self) -> float:
        before = self.log_probability()
        return min(1.0, max(0.0, math.exp(self._apply(1, commit=False) - before)))

    def update(self, bit: int) -> None:
        self._apply(int(bit), commit=True)
        self.history.append(int(bit))
        self.length += 1
