"""Precommitted reservoir hyperparameters.

Size and seed lists below were chosen before any held-out measurement.
Every sweep entry is reported. None is dropped after a score is seen.
``cybernetic`` is a name alias of ``cybernetic_reservoir``; it is not a second substrate.
"""

from __future__ import annotations

from pslm.reservoir.substrate import ReservoirSpec

COMMON = {
    "density_millis": 100,
    "leak_num": 0,
    "leak_den": 1,
    "gain_shift": 3,
    "code_bits": 10,
    "clip": 127,
    "input_gain": 8,
}

# (mode, size, seed). The first row is the forward cybernetic mode.
SWEEP = (
    ("cybernetic_reservoir", 48, 0),
    ("cybernetic_reservoir_n32_s0", 32, 0),
    ("cybernetic_reservoir_n48_s1", 48, 1),
    ("cybernetic_reservoir_n64_s2", 64, 2),
)

ALIAS_OF = {"cybernetic": "cybernetic_reservoir"}


def make_spec(size: int, seed: int) -> ReservoirSpec:
    return ReservoirSpec(
        size=size,
        density_millis=COMMON["density_millis"],
        seed=seed,
        leak_num=COMMON["leak_num"],
        leak_den=COMMON["leak_den"],
        gain_shift=COMMON["gain_shift"],
        code_bits=COMMON["code_bits"],
        clip=COMMON["clip"],
        input_gain=COMMON["input_gain"],
    )


def mode_spec(mode: str) -> ReservoirSpec | None:
    target = ALIAS_OF.get(mode, mode)
    for name, size, seed in SWEEP:
        if name == target:
            return make_spec(size, seed)
    return None
