"""64-bit xorshift* PRNG. Integer only, so x86 and ARM CPython match bit for bit.

The recurrence is the one from Vigna (2014), xorshift64*:

    x ^= x >> 12
    x ^= x << 25
    x ^= x >> 27
    state = x
    output = x * 0x2545F4914F6CDD1D  (mod 2^64)

A zero seed is mapped to the fixed odd constant 0x9E3779B97F4A7C15 before the
first step. The multiplier output is not fed back into the state.
"""

from __future__ import annotations

MASK64 = (1 << 64) - 1
ZERO_SEED = 0x9E3779B97F4A7C15
_MUL = 0x2545F4914F6CDD1D


class XorShift64Star:
    def __init__(self, seed: int):
        state = int(seed) & MASK64
        if state == 0:
            state = ZERO_SEED
        self.state = state

    def next_u64(self) -> int:
        x = self.state
        x ^= x >> 12
        x &= MASK64
        x ^= (x << 25) & MASK64
        x ^= x >> 27
        x &= MASK64
        self.state = x
        return (x * _MUL) & MASK64
