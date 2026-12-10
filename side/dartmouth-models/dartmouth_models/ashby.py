"""W. Ross Ashby: the homeostat (1948) and ultrastability.

Four units push on each other through weighted connections. If any unit's
value leaves its safe range, that unit throws away its incoming weights and
draws new ones at random. Nothing computes a solution; the machine keeps
re-rolling until it lands in an arrangement that holds itself steady, and
then it stops changing. Ashby's point was that adaptation can be this blind.

    machine = Homeostat(units=4, seed=0)
    machine.run(steps=5000)        # {"stable": True, "rewirings": ..., "settled_at": ...}
    machine.disturb()              # reverse a connection, as Ashby did, and run again
"""

from __future__ import annotations

import random


class Homeostat:
    def __init__(self, units: int = 4, limit: float = 1.0, dt: float = 0.1, seed: int = 0):
        self.n, self.limit, self.dt = units, limit, dt
        self.rng = random.Random(seed)
        self.weights = [[self._draw() for _ in range(units)] for _ in range(units)]
        self.values = [self.rng.uniform(-0.5, 0.5) for _ in range(units)]
        self.rewirings = 0

    def _draw(self) -> float:
        return self.rng.uniform(-1.0, 1.0)

    def step(self) -> bool:
        """Advance one time step. Returns True if a unit went out of range and re-rolled."""
        change = [sum(self.weights[i][j] * self.values[j] for j in range(self.n)) for i in range(self.n)]
        self.values = [v + self.dt * c for v, c in zip(self.values, change)]
        tripped = False
        for i, v in enumerate(self.values):
            if abs(v) > self.limit:
                self.weights[i] = [self._draw() for _ in range(self.n)]
                self.values[i] = self.rng.uniform(-0.5, 0.5)
                self.rewirings += 1
                tripped = True
        return tripped

    def run(self, steps: int = 5000, quiet: int = 1000) -> dict:
        """Run until ``quiet`` steps pass with no re-roll and every value near zero, or ``steps`` run out."""
        calm = 0
        for t in range(1, steps + 1):
            calm = 0 if self.step() else calm + 1
            if calm >= quiet and max(abs(v) for v in self.values) < 0.05 * self.limit:
                return {"stable": True, "rewirings": self.rewirings, "settled_at": t}
        return {"stable": False, "rewirings": self.rewirings, "settled_at": None}

    def disturb(self, unit: int = 0, source: int = 1, kick: float = 0.4) -> None:
        """Reverse one connection and knock the values off rest."""
        self.weights[unit][source] = -self.weights[unit][source]
        self.weights[unit][unit] = abs(self.weights[unit][unit])        # make this unit self-exciting
        self.values = [kick if i % 2 == 0 else -kick for i in range(self.n)]
