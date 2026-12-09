"""Integer echo-state substrate, version 2. Fades its memory, and takes numbers.

Version 1 (``substrate.py``) is left as it was, so its logged rows still
reproduce. Measured on 2026-12-09, version 1 never forgets its starting state:
two runs from different states, fed the same input, still differ in 47 of 48
units after 1,000 steps. A readout cannot generalise from a state like that.
Two things caused it, and this module changes both.

1. Saturate, do not wrap. Version 1 folds a unit back into range modulo
   ``2*clip+1``, which keeps a difference between two trajectories at full
   size. Here a unit is clamped to ``[-ONE, ONE]``, and the recurrent sum is
   scaled by ``gain_num / 2**gain_shift`` before the clamp.

2. A numeric input path. Version 1 turns every input symbol into weights by
   hashing its name, so signal level 7 and level 8 are unrelated. That is right
   for letters and wrong for a signal. ``step`` still hashes a symbol.
   ``step_value`` takes an integer in ``[-ONE, ONE]`` and drives every unit in
   proportion to it.

State is fixed-point: ``ONE`` (4096) stands for 1.0. One step, per unit::

    pre  = (sum of signed neighbour states) * gain_num >> gain_shift
           + input drive + bias
    act  = clamp(pre, -ONE, ONE)
    new  = old + (act - old) * rate_num / rate_den

The contraction bound is on the maximum row sum, which is the degree, because
every recurrent weight is +1 or -1::

    degree * gain_num < 2**gain_shift

Under that bound the real-valued map shrinks the largest difference between
two trajectories on every step: the clamp never widens a difference, and the
update is a weighted mean of the old state and the clamped value. Integer
truncation adds at most a few units of the last place, so two trajectories end
within a few counts of each other out of 4096. ``tests/test_reservoir_v2.py``
measures that.

Everything is integer arithmetic on a fixed PRNG, so x86 and ARM agree bit
for bit.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

from pslm.reservoir.prng import MASK64, XorShift64Star
from pslm.reservoir.substrate import div_trunc, scale_down, sparse_signed

ONE = 4096
_MAGIC = b"RSR2"
_INPUT_DOMAIN = b"pslm.reservoir.v2.input\0"


def signed_below(prng: XorShift64Star, bound: int) -> int:
    """A value in ``[-bound, bound]`` from one PRNG draw."""
    if bound <= 0:
        return 0
    return int(prng.next_u64() % (2 * bound + 1)) - bound


def clamp(value: int, limit: int) -> int:
    if value > limit:
        return limit
    if value < -limit:
        return -limit
    return value


@dataclass(frozen=True)
class ReservoirSpecV2:
    size: int
    density_millis: int
    seed: int
    gain_num: int
    gain_shift: int
    rate_num: int
    rate_den: int
    input_amp: int
    bias_amp: int
    code_bits: int

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError("reservoir size must be at least 2")
        if self.density_millis < 1 or self.density_millis > 1000:
            raise ValueError("density_millis must be in 1..1000")
        if self.seed < 0 or self.seed > MASK64:
            raise ValueError("seed must fit in an unsigned 64-bit integer")
        if self.gain_shift < 0 or self.gain_shift > 30 or self.gain_num < 1:
            raise ValueError("gain must be a positive num over 2**shift")
        if self.rate_den < 1 or self.rate_num < 1 or self.rate_num > self.rate_den:
            raise ValueError("update rate must satisfy 0 < rate_num <= rate_den")
        if self.input_amp < 1 or self.input_amp > 4 * ONE:
            raise ValueError("input_amp must be in 1..4*ONE")
        if self.bias_amp < 0 or self.bias_amp > ONE:
            raise ValueError("bias_amp must be in 0..ONE")
        if self.code_bits < 1 or self.code_bits > 16:
            raise ValueError("code_bits must be in 1..16")
        if self.degree() * self.gain_num >= (1 << self.gain_shift):
            raise ValueError("reservoir is not a contraction: degree * gain_num must be below 2**gain_shift")

    def degree(self) -> int:
        raw = (self.size * self.density_millis) // 1000
        degree = raw if raw > 0 else 1
        limit = self.size - 1
        return limit if degree > limit else degree

    def as_dict(self) -> dict:
        return {
            "bias_amp": self.bias_amp,
            "code_bits": self.code_bits,
            "contraction_den": 1 << self.gain_shift,
            "contraction_num": self.degree() * self.gain_num,
            "degree": self.degree(),
            "density_millis": self.density_millis,
            "gain_num": self.gain_num,
            "gain_shift": self.gain_shift,
            "input_amp": self.input_amp,
            "one": ONE,
            "rate_den": self.rate_den,
            "rate_num": self.rate_num,
            "seed": self.seed,
            "size": self.size,
            "version": 2,
        }


class ReservoirV2:
    """Frozen dynamical substrate with fading memory. ``learned_parameters`` is always 0."""

    def __init__(self, spec, recurrent, projection, bias, value_weights):
        self.spec = spec
        self.recurrent = recurrent
        self.projection = projection
        self.bias = bias
        self.value_weights = value_weights
        self._input_cache: dict[str, tuple[int, ...]] = {}
        self._bytes: bytes | None = None

    @classmethod
    def generate(cls, spec: ReservoirSpecV2) -> ReservoirV2:
        prng = XorShift64Star(spec.seed)
        degree = spec.degree()
        recurrent = tuple(sparse_signed(prng, spec.size, degree, forbid=index) for index in range(spec.size))
        projection = tuple(sparse_signed(prng, spec.size, spec.size, forbid=None) for _ in range(spec.code_bits))
        bias = tuple(signed_below(prng, spec.bias_amp) for _ in range(spec.size))
        value_weights = tuple(signed_below(prng, spec.input_amp) for _ in range(spec.size))
        return cls(spec, recurrent, projection, bias, value_weights)

    def learned_parameters(self) -> int:
        return 0

    def fixed_weight_count(self) -> int:
        total = len(self.bias) + len(self.value_weights)
        for edges in self.recurrent:
            total += len(edges)
        for edges in self.projection:
            total += len(edges)
        return total

    def zeros(self) -> tuple[int, ...]:
        return tuple(0 for _ in range(self.spec.size))

    def input_weights(self, symbol: str) -> tuple[int, ...]:
        """Dense drive for a symbol, hashed from its name. For letters, not for signal levels."""
        cached = self._input_cache.get(symbol)
        if cached is not None:
            return cached
        digest = hashlib.sha256(_INPUT_DOMAIN + symbol.encode("utf-8")).digest()
        mixed = int.from_bytes(digest[:8], "little") ^ (self.spec.seed & MASK64)
        prng = XorShift64Star(mixed)
        weights = tuple(signed_below(prng, self.spec.input_amp) for _ in range(self.spec.size))
        self._input_cache[symbol] = weights
        return weights

    def _advance(self, state: tuple[int, ...], drive) -> tuple[int, ...]:
        spec = self.spec
        gain_num = spec.gain_num
        gain_shift = spec.gain_shift
        rate_num = spec.rate_num
        rate_den = spec.rate_den
        bias = self.bias
        new = [0] * spec.size
        for index, edges in enumerate(self.recurrent):
            total = 0
            for column, sign in edges:
                total += sign * state[column]
            pre = scale_down(total * gain_num, gain_shift) + drive[index] + bias[index]
            act = clamp(pre, ONE)
            old = state[index]
            new[index] = old + div_trunc((act - old) * rate_num, rate_den)
        return tuple(new)

    def step(self, state: tuple[int, ...], symbol: str) -> tuple[int, ...]:
        """Advance on a categorical symbol (a letter, a phoneme, a word)."""
        return self._advance(state, self.input_weights(symbol))

    def step_value(self, state: tuple[int, ...], value: int) -> tuple[int, ...]:
        """Advance on a number in ``[-ONE, ONE]``. Nearby values give nearby drives."""
        value = clamp(int(value), ONE)
        drive = [div_trunc(weight * value, ONE) for weight in self.value_weights]
        return self._advance(state, drive)

    def code(self, state: tuple[int, ...]) -> str:
        bits = 0
        for bit, edges in enumerate(self.projection):
            total = 0
            for column, sign in edges:
                total += sign * state[column]
            if total > 0:
                bits |= 1 << bit
        return format(bits, "0" + str(self.spec.code_bits) + "b")

    def substrate_bytes(self) -> bytes:
        cached = self._bytes
        if cached is not None:
            return cached
        spec = self.spec
        body = bytearray(
            struct.pack(
                "<4s10IQ",
                _MAGIC,
                spec.size,
                spec.density_millis,
                spec.degree(),
                spec.gain_num,
                spec.gain_shift,
                spec.rate_num,
                spec.rate_den,
                spec.input_amp,
                spec.bias_amp,
                spec.code_bits,
                spec.seed & MASK64,
            )
        )
        for group in (self.recurrent, self.projection):
            for edges in group:
                body += struct.pack("<H", len(edges))
                for column, sign in edges:
                    body += struct.pack("<Hb", column, sign)
        for value in self.bias:
            body += struct.pack("<i", value)
        for value in self.value_weights:
            body += struct.pack("<i", value)
        frozen = bytes(body)
        self._bytes = frozen
        return frozen

    def sha256(self) -> str:
        return hashlib.sha256(self.substrate_bytes()).hexdigest()
