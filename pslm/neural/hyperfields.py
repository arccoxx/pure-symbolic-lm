"""Hyperdimensional substrate.

Symbols from the symbolic trace are bound into a bipolar hypervector. There
is no arccoxx hyperfields package to import; this is a minimal bind/bundle
readout with a fixed seed, kept behind the same substrate interface.
"""

from __future__ import annotations

from pslm.hal.backend import Backend, matmul

DIM = 64


class Hyperfields:
    name = "hyperfields"
    learned = True

    def __init__(self, backend: Backend):
        self.backend = backend
        self.readout = [[1.0 / DIM] * DIM]

    def parameter_count(self) -> int:
        return DIM

    def run(self, core: dict) -> dict:
        vector = [1.0] * DIM
        for item in core.get("trace") or []:
            vector = _bind(vector, _atom(f"{item.get('layer')}:{item.get('id')}") )
        score = matmul([vector], _transpose(self.readout), self.backend)
        return {
            "learned_parameters": self.parameter_count(),
            "output": core["output"],
            "score": score[0][0],
            "substrate": self.name,
            "upstream": "local-bipolar",
        }


def _atom(token: str) -> list[float]:
    value = 2166136261
    for char in token:
        value ^= ord(char)
        value = (value * 16777619) & 0xFFFFFFFF
    vector = []
    state = value or 1
    for _ in range(DIM):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        vector.append(1.0 if state & 1 else -1.0)
    return vector


def _bind(left: list[float], right: list[float]) -> list[float]:
    return [a * b for a, b in zip(left, right)]


def _transpose(rows):
    return [list(col) for col in zip(*rows)]
