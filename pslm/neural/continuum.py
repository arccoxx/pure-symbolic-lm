"""Continuum-matrix substrate.

Weights are an integral kernel K(x, y), not a discrete matrix of independent
entries. The operator is a quadrature of the heat kernel, the same identity
described in arccoxx/continuum-matrix (README only; that repository has no
importable library).
"""

from __future__ import annotations

import math

from pslm.hal.backend import Backend, matmul


class ContinuumMatrix:
    name = "continuum"
    learned = True

    def __init__(self, backend: Backend):
        self.backend = backend
        self.bandwidth = 0.35
        self.points = 16
        self.readout = [[1.0 / self.points] * self.points]

    def parameter_count(self) -> int:
        return 1 + self.points

    def run(self, core: dict) -> dict:
        grid = [(-1.0 + 2.0 * i / (self.points - 1)) for i in range(self.points)]
        signal = _signal(core, grid)
        kernel = [
            [_heat(self.bandwidth, x, y) for y in grid]
            for x in grid
        ]
        weights = _trapezoid_weights(grid)
        weighted = [[kernel[i][j] * weights[j] for j in range(self.points)] for i in range(self.points)]
        transformed = matmul(weighted, [[value] for value in signal], self.backend)
        flat = [row[0] for row in transformed]
        score = matmul([flat], _transpose(self.readout), self.backend)
        return {
            "learned_parameters": self.parameter_count(),
            "output": core["output"],
            "score": score[0][0],
            "substrate": self.name,
            "upstream": "local-heat-kernel",
        }


def _heat(bandwidth: float, left: float, right: float) -> float:
    return math.exp(-((left - right) ** 2) / (4.0 * bandwidth)) / math.sqrt(4.0 * math.pi * bandwidth)


def _trapezoid_weights(grid: list[float]) -> list[float]:
    weights = []
    for index in range(len(grid)):
        if index == 0:
            weights.append(0.5 * (grid[1] - grid[0]))
        elif index == len(grid) - 1:
            weights.append(0.5 * (grid[-1] - grid[-2]))
        else:
            weights.append(0.5 * (grid[index + 1] - grid[index - 1]))
    return weights


def _signal(core: dict, grid: list[float]) -> list[float]:
    text = f"{core.get('task','')}|{core.get('output','')}"
    values = []
    for index, point in enumerate(grid):
        acc = 0.0
        for char in text:
            acc += math.cos((ord(char) % 17) * point + index)
        values.append(acc / max(1, len(text)))
    return values


def _transpose(rows):
    return [list(col) for col in zip(*rows)]
