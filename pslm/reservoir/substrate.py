"""Fixed integer echo-state substrate.

The recurrent weights are sparse and ternary, drawn from :class:`XorShift64Star`
and then frozen. Nothing in this module names a letter, a phoneme, or a task.
Size, density, leak, gain shift, code width, clip, input gain, and seed are the
only knobs. They are hyperparameters, not a hand-built graph.

``degree < 2**gain_shift`` is required and logged as the integer spectral ratio
``degree / 2**gain_shift``: the maximum absolute recurrent row sum over the
fixed-point unit. The update does not divide by that unit. Dividing did, and
every trajectory collapsed to 0. The bound is a centered fold into
``[-clip, clip]`` (modulo ``2*clip+1``). With leak ``0/1`` the previous state
enters only through the recurrent sum.

A constant bias of ``2**gain_shift`` is added on every unit. It is one scalar,
not a per-edge design. The code of a state is a dense random sign pattern, one
sign per unit, because a code as sparse as the recurrent degree collapsed
distinct states onto one bucket.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

from pslm.reservoir.prng import MASK64, XorShift64Star

_MAGIC = b"RSR1"
_INPUT_DOMAIN = b"pslm.reservoir.input\0"


def scale_down(value: int, shift: int) -> int:
    """Divide by ``2**shift``, truncating toward zero. Deterministic on every host."""
    if shift <= 0:
        return value
    if value < 0:
        return -((-value) >> shift)
    return value >> shift


def div_trunc(numer: int, denom: int) -> int:
    """Integer division truncating toward zero."""
    if denom <= 0:
        raise ValueError("denom must be positive")
    if numer < 0:
        return -((-numer) // denom)
    return numer // denom


def sparse_signed(prng: XorShift64Star, width: int, count: int, forbid: int | None) -> tuple[tuple[int, int], ...]:
    """``count`` distinct columns with signs in {+1, -1}, sorted by column."""
    if count < 1 or width < 1:
        raise ValueError("sparse row needs a positive width and count")
    used: set[int] = set()
    if forbid is not None:
        used.add(forbid)
    if count > width - len(used):
        raise ValueError("not enough columns for the requested degree")
    chosen: list[tuple[int, int]] = []
    while len(chosen) < count:
        column = prng.next_u64() % width
        if column in used:
            continue
        sign = 1 if (prng.next_u64() & 1) == 0 else -1
        used.add(column)
        chosen.append((column, sign))
    chosen.sort(key=lambda item: item[0])
    return tuple(chosen)


@dataclass(frozen=True)
class ReservoirSpec:
    size: int
    density_millis: int
    seed: int
    leak_num: int
    leak_den: int
    gain_shift: int
    code_bits: int
    clip: int
    input_gain: int

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError("reservoir size must be at least 2")
        if self.density_millis < 1 or self.density_millis > 1000:
            raise ValueError("density_millis must be in 1..1000")
        if self.seed < 0 or self.seed > MASK64:
            raise ValueError("seed must fit in an unsigned 64-bit integer")
        if self.leak_den < 1 or self.leak_num < 0 or self.leak_num >= self.leak_den:
            raise ValueError("leak must satisfy 0 <= leak_num < leak_den")
        if self.gain_shift < 0 or self.gain_shift > 30:
            raise ValueError("gain_shift out of range")
        if self.code_bits < 1 or self.code_bits > 16:
            raise ValueError("code_bits must be in 1..16")
        if self.clip < 1:
            raise ValueError("clip must be positive")
        if self.input_gain < 1:
            raise ValueError("input_gain must be positive")
        if self.spectral_radius_num() >= self.spectral_radius_den():
            raise ValueError("reservoir is not an integer contraction")

    def degree(self) -> int:
        raw = (self.size * self.density_millis) // 1000
        degree = raw if raw > 0 else 1
        limit = self.size - 1
        if degree > limit:
            return limit
        return degree

    def spectral_radius_num(self) -> int:
        return self.degree()

    def spectral_radius_den(self) -> int:
        return 1 << self.gain_shift

    def bias(self) -> int:
        """Fixed-point unit. Same scalar on every unit, so the echo sits above truncation."""
        return 1 << self.gain_shift

    def as_dict(self) -> dict:
        return {
            "bias": self.bias(),
            "clip": self.clip,
            "code_bits": self.code_bits,
            "degree": self.degree(),
            "density_millis": self.density_millis,
            "gain_shift": self.gain_shift,
            "input_gain": self.input_gain,
            "leak_den": self.leak_den,
            "leak_num": self.leak_num,
            "seed": self.seed,
            "size": self.size,
            "spectral_radius_den": self.spectral_radius_den(),
            "spectral_radius_num": self.spectral_radius_num(),
        }


class Reservoir:
    """Frozen dynamical substrate. ``learned_parameters`` is always 0."""

    def __init__(
        self,
        spec: ReservoirSpec,
        recurrent: tuple[tuple[tuple[int, int], ...], ...],
        projection: tuple[tuple[tuple[int, int], ...], ...],
    ):
        self.spec = spec
        self.recurrent = recurrent
        self.projection = projection
        self._input_cache: dict[str, tuple[tuple[int, int], ...]] = {}
        self._bytes: bytes | None = None

    @classmethod
    def generate(cls, spec: ReservoirSpec) -> Reservoir:
        prng = XorShift64Star(spec.seed)
        degree = spec.degree()
        recurrent = tuple(sparse_signed(prng, spec.size, degree, forbid=index) for index in range(spec.size))
        # One random sign per unit. A sparse code of `degree` bits collapsed distinct states.
        projection = tuple(sparse_signed(prng, spec.size, spec.size, forbid=None) for _ in range(spec.code_bits))
        return cls(spec, recurrent, projection)

    def learned_parameters(self) -> int:
        return 0

    def fixed_weight_count(self) -> int:
        total = 0
        for edges in self.recurrent:
            total += len(edges)
        for edges in self.projection:
            total += len(edges)
        return total

    def zeros(self) -> tuple[int, ...]:
        return tuple(0 for _ in range(self.spec.size))

    def input_edges(self, symbol: str) -> tuple[tuple[int, int], ...]:
        cached = self._input_cache.get(symbol)
        if cached is not None:
            return cached
        digest = hashlib.sha256(_INPUT_DOMAIN + symbol.encode("utf-8")).digest()
        mixed = int.from_bytes(digest[:8], "little") ^ (self.spec.seed & MASK64)
        edges = sparse_signed(XorShift64Star(mixed), self.spec.size, self.spec.degree(), forbid=None)
        self._input_cache[symbol] = edges
        return edges

    def step(self, state: tuple[int, ...], symbol: str) -> tuple[int, ...]:
        spec = self.spec
        width = spec.size
        leak_num = spec.leak_num
        leak_new = spec.leak_den - leak_num
        leak_den = spec.leak_den
        clip = spec.clip
        modulus = clip * 2 + 1
        gain = spec.input_gain
        bias = spec.bias()
        forced = [bias] * width
        for unit, sign in self.input_edges(symbol):
            forced[unit] += sign * gain
        new = [0] * width
        for index, edges in enumerate(self.recurrent):
            total = forced[index]
            for column, sign in edges:
                total += sign * state[column]
            mixed = leak_num * state[index] + leak_new * total
            value = div_trunc(mixed, leak_den)
            value %= modulus
            if value > clip:
                value -= modulus
            new[index] = value
        return tuple(new)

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
        header = struct.pack(
            "<4s14IQ",
            _MAGIC,
            spec.size,
            spec.density_millis,
            spec.degree(),
            spec.degree(),
            spec.size,
            spec.leak_num,
            spec.leak_den,
            spec.gain_shift,
            spec.code_bits,
            spec.clip,
            spec.input_gain,
            spec.spectral_radius_num(),
            spec.spectral_radius_den(),
            spec.bias(),
            spec.seed & MASK64,
        )
        body = bytearray(header)
        for edges in self.recurrent:
            body += struct.pack("<H", len(edges))
            for column, sign in edges:
                body += struct.pack("<Hb", column, sign)
        for edges in self.projection:
            body += struct.pack("<H", len(edges))
            for column, sign in edges:
                body += struct.pack("<Hb", column, sign)
        frozen = bytes(body)
        self._bytes = frozen
        return frozen

    def sha256(self) -> str:
        return hashlib.sha256(self.substrate_bytes()).hexdigest()
