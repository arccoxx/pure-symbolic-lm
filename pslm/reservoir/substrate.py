"""Fixed integer echo-state reservoir.

Jaeger (2001) separates a random recurrent map, which is never trained, from
a readout, which is. This module is only the map. Weights are drawn from
SplitMix64 and then frozen. The spectral-radius bound is a rational scale on
the absolute row sum (Gershgorin), so the bound is an integer comparison and
does not depend on a float eigenvalue routine.

The nonlinearity is saturation to a fixed-point box. Leak, scale, and the
input hash are constants of the map, not trained parameters and not extra
sweep knobs. The sweep chooses size, density, spectral radius, and seed.
"""

from __future__ import annotations

import functools
import hashlib

from pslm.reservoir.prng import SplitMix64

SCALE = 256
LEAK_NUM = 1
LEAK_DEN = 2
INPUT_DIM = 16
INPUT_HOT = 4
_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211
_MASK = (1 << 64) - 1

# Chosen before any held-out measurement. The headline is the first row.
# Later rows are reported; none of them is promoted after the fact.
SWEEP = (
    {"size": 32, "density_num": 1, "density_den": 5, "radius_num": 4, "radius_den": 5, "seed": 1},
    {"size": 16, "density_num": 1, "density_den": 5, "radius_num": 4, "radius_den": 5, "seed": 1},
    {"size": 32, "density_num": 1, "density_den": 5, "radius_num": 4, "radius_den": 5, "seed": 2},
)
HEADLINE = SWEEP[0]


def constants() -> dict:
    return {
        "input_dim": INPUT_DIM,
        "input_hot": INPUT_HOT,
        "leak_den": LEAK_DEN,
        "leak_num": LEAK_NUM,
        "scale": SCALE,
    }


def observation_width_for(size: int) -> int:
    """Fold width derived from size. Not a separate hyperparameter."""
    return max(4, size // 4)


@functools.lru_cache(maxsize=4096)
def symbol_drive(symbol: str) -> tuple:
    """Fixed FNV-1a code. Not trained, and not drawn from the reservoir seed."""
    h = _FNV_OFFSET
    for byte in symbol.encode("utf-8"):
        h ^= byte
        h = (h * _FNV_PRIME) & _MASK
    acc = [0] * INPUT_DIM
    for k in range(INPUT_HOT):
        h ^= (k + 1) * _FNV_PRIME
        h = (h * _FNV_PRIME) & _MASK
        index = h % INPUT_DIM
        sign = SCALE if (h & 1) == 0 else -SCALE
        acc[index] = sign
    return tuple(acc)


class Reservoir:
    def __init__(
        self,
        *,
        size: int,
        density_num: int,
        density_den: int,
        radius_num: int,
        radius_den: int,
        seed: int,
    ):
        self.size = _positive(size, "size")
        self.density_num = _positive(density_num, "density_num")
        self.density_den = _positive(density_den, "density_den")
        self.radius_num = _positive(radius_num, "radius_num")
        self.radius_den = _positive(radius_den, "radius_den")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = seed
        if self.density_num > self.density_den:
            raise ValueError("density must be a rational at most 1")
        if self.radius_num >= self.radius_den:
            raise ValueError("spectral radius must be a rational strictly below 1")
        self.observation_width = observation_width_for(self.size)
        self.recurrent, self.row_sum, self.incoming_input, self.input_row_sum = _generate(self)
        self._bytes: bytes | None = None
        self._sha: str | None = None

    @classmethod
    def from_spec(cls, spec: dict) -> "Reservoir":
        return cls(
            size=int(spec["size"]),
            density_num=int(spec["density_num"]),
            density_den=int(spec["density_den"]),
            radius_num=int(spec["radius_num"]),
            radius_den=int(spec["radius_den"]),
            seed=int(spec["seed"]),
        )

    def hyperparameters(self) -> dict:
        return {
            "density": f"{self.density_num}/{self.density_den}",
            "density_den": self.density_den,
            "density_num": self.density_num,
            "radius_den": self.radius_den,
            "radius_num": self.radius_num,
            "seed": self.seed,
            "size": self.size,
            "spectral_radius": f"{self.radius_num}/{self.radius_den}",
        }

    def edge_count(self) -> int:
        total = 0
        for edges in self.recurrent:
            total += len(edges)
        for edges in self.incoming_input:
            total += len(edges)
        return total

    def zeros(self) -> tuple:
        return tuple(0 for _ in range(self.size))

    def step(self, state: tuple, symbol: str) -> tuple:
        drive = symbol_drive(symbol)
        nxt = [0] * self.size
        for index in range(self.size):
            acc = 0
            for src, weight in self.recurrent[index]:
                acc += weight * state[src]
            row = self.row_sum[index] or 1
            scaled = (acc * self.radius_num) // (row * self.radius_den)
            in_acc = 0
            for src, weight in self.incoming_input[index]:
                in_acc += weight * drive[src]
            in_row = self.input_row_sum[index] or 1
            activated = scaled + (in_acc // in_row)
            if activated > SCALE:
                activated = SCALE
            elif activated < -SCALE:
                activated = -SCALE
            mixed = ((LEAK_DEN - LEAK_NUM) * state[index] + LEAK_NUM * activated) // LEAK_DEN
            if mixed > SCALE:
                mixed = SCALE
            elif mixed < -SCALE:
                mixed = -SCALE
            nxt[index] = mixed
        return tuple(nxt)

    def observe(self, state: tuple) -> str:
        """Sign fold of the whole state. Not a trained projection.

        Positive and negative activations flip different bits. A zero unit
        contributes nothing. Which bit a unit touches is `index mod width`,
        and width is `max(4, size // 4)`. The fold is a fixed function of the
        frozen state, not a layer that error is allowed to edit.
        """
        width = self.observation_width
        bits = 0
        half = width // 2
        for index, value in enumerate(state):
            if value > 0:
                bits ^= 1 << (index % width)
            elif value < 0:
                bits ^= 1 << ((index + half) % width)
        return format(bits, "0" + str(width) + "b")

    def canonical_bytes(self) -> bytes:
        if self._bytes is None:
            self._bytes = _encode(self)
        return self._bytes

    def sha256(self) -> str:
        if self._sha is None:
            self._sha = hashlib.sha256(self.canonical_bytes()).hexdigest()
        return self._sha


def _positive(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _generate(reservoir: Reservoir):
    prng = SplitMix64(reservoir.seed)
    recurrent = []
    row_sum = []
    for _dst in range(reservoir.size):
        edges = []
        for src in range(reservoir.size):
            if prng.next_u64() % reservoir.density_den < reservoir.density_num:
                weight = 1 if (prng.next_u64() & 1) == 0 else -1
                edges.append((src, weight))
        recurrent.append(tuple(edges))
        row_sum.append(len(edges))
    incoming = []
    input_row = []
    for _dst in range(reservoir.size):
        edges = []
        for src in range(INPUT_DIM):
            if prng.next_u64() % reservoir.density_den < reservoir.density_num:
                weight = 1 if (prng.next_u64() & 1) == 0 else -1
                edges.append((src, weight))
        incoming.append(tuple(edges))
        input_row.append(len(edges))
    return tuple(recurrent), tuple(row_sum), tuple(incoming), tuple(input_row)


def _encode(reservoir: Reservoir) -> bytes:
    lines = [
        "PSLMRES1",
        f"size={reservoir.size}",
        f"density={reservoir.density_num}/{reservoir.density_den}",
        f"radius={reservoir.radius_num}/{reservoir.radius_den}",
        f"seed={reservoir.seed}",
        f"scale={SCALE}",
        f"leak={LEAK_NUM}/{LEAK_DEN}",
        f"input_dim={INPUT_DIM}",
        f"input_hot={INPUT_HOT}",
        f"observation_width={reservoir.observation_width}",
    ]
    for dst, edges in enumerate(reservoir.recurrent):
        for src, weight in edges:
            lines.append(f"R\t{dst}\t{src}\t{weight}")
    for dst, edges in enumerate(reservoir.incoming_input):
        for src, weight in edges:
            lines.append(f"I\t{dst}\t{src}\t{weight}")
    return ("\n".join(lines) + "\n").encode("ascii")
