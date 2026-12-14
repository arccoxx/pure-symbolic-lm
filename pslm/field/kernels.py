"""Seed fields taken from the formulas already in the repo.

The heat kernel and the time-neuron wave are continuous, and the moduli below
are derived from those formulas. Peak counting, a real-line extension of the
hypervector hash, and a real-line extension of the reservoir code are not
continuous. Those three raise :class:`NotContinuous` instead of carrying a
made-up Lipschitz constant.

The float implementations in ``pslm.neural`` are a different approximation.
Nothing here imports them, and nothing here calls ``math`` or binary floats.
"""

from __future__ import annotations

from fractions import Fraction

from pslm.field.arithmetic import (
    Interval,
    cos_fraction,
    exp_fraction,
    pi_interval,
    sin_fraction,
    snap_dyadic,
    sqrt_interval,
    tighten,
    two_pow,
)
from pslm.field.domain import Box, Grid
from pslm.field.field import Field, discrete_field
from pslm.field.modulus import LipschitzModulus

BETA = Fraction(7, 20)
HEAT_POINTS = 16
TIME_FREQUENCIES = (Fraction(1), Fraction(2), Fraction(3), Fraction(5))
TIME_DECAYS = (Fraction(3, 20), Fraction(1, 5), Fraction(1, 4), Fraction(3, 10))
HYPER_DIM = 64


class NotContinuous(Exception):
    """The named map has no constructive modulus, and none is invented for it."""

    def __init__(self, name: str, reason: str, witness: dict):
        self.name = name
        self.reason = reason
        self.witness = witness
        super().__init__(f"{name}: {reason}")


def heat_lipschitz() -> Fraction:
    """Upper bound of ``(40/7) / sqrt(4 * pi * beta)`` on the box ``[-1, 1]^2``.

    ``|exp(-u) - exp(-v)| <= |u - v|`` for ``u, v >= 0``, because
    ``1 - exp(-t) <= t``. On this box ``|u(p) - u(q)| <= (2/beta) ||p - q||_∞``
    and ``2/beta = 40/7``. Dividing by a lower bound of the sqrt produces an
    upper bound of the Lipschitz constant.
    """
    pi = pi_interval(64)
    radicand = pi * Fraction(7, 5)
    root = sqrt_interval(radicand, 64)
    if root.lo <= 0:
        raise RuntimeError("heat-kernel scale is not positive")
    return Fraction(40, 7) / root.lo


def _heat_interval(x: Fraction, y: Fraction, bits: int) -> Interval:
    beta = BETA
    diff = x - y
    exponent = -(diff * diff) / (4 * beta)
    width = exp_fraction(exponent, bits + 4)
    scale = sqrt_interval(pi_interval(bits + 8) * Fraction(7, 5), bits + 4)
    return snap_dyadic(width / scale, bits)


def heat_kernel_field() -> Field:
    lipschitz = heat_lipschitz()
    upper = Fraction(1) / sqrt_interval(pi_interval(64) * Fraction(7, 5), 64).lo

    def evaluate(point, n: int) -> Fraction:
        bits = max(int(n) + 2, 2)

        def produce(width_bits: int) -> Interval:
            return _heat_interval(point[0], point[1], width_bits)

        return tighten(produce, bits).mid()

    return Field(
        name="heat-kernel",
        domain=Box(((-1, 1), (-1, 1))),
        grid=Grid((Fraction(2, 15), Fraction(2, 15))),
        modulus=LipschitzModulus(lipschitz, "heat kernel on [-1,1]^2; see heat_lipschitz"),
        range_interval=(Fraction(0), upper),
        evaluator=evaluate,
        continuity="lipschitz",
        certificate={
            "beta": "7/20",
            "formula": "exp(-(x-y)^2/(4*beta))/sqrt(4*pi*beta)",
            "grid_spacing": "2/15",
            "kind": "heat-kernel",
            "source": "pslm.neural.continuum.ContinuumMatrix bandwidth 0.35 and 16-point grid",
        },
        exact=False,
    )


def _trapezoid(grid: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    weights = []
    last = len(grid) - 1
    for index in range(len(grid)):
        if index == 0:
            weights.append(Fraction(1, 2) * (grid[1] - grid[0]))
        elif index == last:
            weights.append(Fraction(1, 2) * (grid[-1] - grid[-2]))
        else:
            weights.append(Fraction(1, 2) * (grid[index + 1] - grid[index - 1]))
    return tuple(weights)


def heat_grid() -> tuple[Fraction, ...]:
    return tuple(Fraction(-1) + Fraction(2) * index / (HEAT_POINTS - 1) for index in range(HEAT_POINTS))


_KERNELS: dict[int, tuple[tuple[Interval, ...], ...]] = {}


def _kernel_matrix(bits: int) -> tuple[tuple[Interval, ...], ...]:
    cached = _KERNELS.get(bits)
    if cached is not None:
        return cached
    grid = heat_grid()
    weights = _trapezoid(grid)
    rows = []
    for left in grid:
        row = []
        for right, weight in zip(grid, weights):
            row.append(_heat_interval(left, right, bits) * weight)
        rows.append(tuple(row))
    matrix = tuple(rows)
    _KERNELS[bits] = matrix
    return matrix


_COS: dict[tuple[int, int, int], Interval] = {}


def _cos_on_grid(residue: int, index: int, bits: int) -> Interval:
    """``cos((ord mod 17) * grid[index] + index)``. 17 residues and 16 nodes cover every signal."""
    key = (residue, index, bits)
    cached = _COS.get(key)
    if cached is not None:
        return cached
    point = heat_grid()[index]
    cached = cos_fraction(Fraction(residue) * point + index, bits)
    _COS[key] = cached
    return cached


def _signal_interval(text: str, point: Fraction, index: int, bits: int) -> Interval:
    del point
    if not text:
        return Interval(0, 0)
    total = Interval(0, 0)
    for char in text:
        total = total + _cos_on_grid(ord(char) % 17, index, bits)
    return total / len(text)


def _quadrature(text: str, bits: int) -> Interval:
    grid = heat_grid()
    matrix = _kernel_matrix(bits)
    signal = tuple(_signal_interval(text, point, index, bits) for index, point in enumerate(grid))
    readout = Fraction(1, HEAT_POINTS)
    score = Interval(0, 0)
    for row in matrix:
        mixed = Interval(0, 0)
        for weight, sample in zip(row, signal):
            mixed = mixed + weight * sample
        score = score + mixed * readout
    return score


def continuum_score_interval(task: str, output: str, precision: int = 8) -> Interval:
    """Quadrature score of the heat operator on ``task|output``, as an enclosure.

    The formula matches ``pslm.neural.continuum``: 16-point trapezoid rule,
    readout ``1/16`` on every node, signal the mean of ``cos((ord(c) mod 17) * x + i)``.
    Grid cosines are cached: only 17 residues and 16 nodes occur.
    """
    precision = max(int(precision), 1)
    text = f"{task}|{output}"
    # bits=20 already encloses the score well inside 2^{-(precision+2)} for precision <= 12.
    bits = max(20, precision + 4)
    enclosure = _quadrature(text, bits)
    target = two_pow(-(precision + 2))
    if enclosure.width() / 2 > target:
        enclosure = tighten(lambda extra, text=text: _quadrature(text, extra), precision + 2)
    return enclosure


def time_wave_lipschitz(spikes: tuple[int, ...] = (1,)) -> Fraction:
    """Each term ``exp(-a t) sin(w t)`` has derivative bounded by ``a + w``."""
    per_pair = sum((decay + freq for decay, freq in zip(TIME_DECAYS, TIME_FREQUENCIES)), Fraction(0))
    return per_pair * len(spikes)


def _wave_interval(time: Fraction, spikes: tuple[int, ...], bits: int) -> Interval:
    total = Interval(0, 0)
    for spike in spikes:
        lag = time - spike
        if lag <= 0:
            continue
        for freq, decay in zip(TIME_FREQUENCIES, TIME_DECAYS):
            total = total + exp_fraction(-decay * lag, bits) * sin_fraction(freq * lag, bits)
    return total


def time_wave_field(spikes: tuple[int, ...] = (1,)) -> Field:
    """The synthesized wave as a function of continuous time on ``[0, 32]``.

    The integer samples in ``pslm.neural.time_neurons`` are this formula at
    integer times, with the same frequencies and the decimal decays read as
    rationals (``0.15 = 3/20``, ``0.2 = 1/5``, ``0.25 = 1/4``, ``0.3 = 3/10``).
    Peak counting is not part of this field.
    """
    spikes = tuple(int(item) for item in spikes)
    if any(item < 0 or item > 32 for item in spikes):
        raise ValueError("spikes must lie in 0..32")
    lipschitz = time_wave_lipschitz(spikes)
    # A loose range: each term is at most 1 in absolute value.
    limit = Fraction(len(spikes) * len(TIME_FREQUENCIES))

    def evaluate(point, n: int) -> Fraction:
        bits = max(int(n) + 2, 2)

        def produce(width_bits: int) -> Interval:
            return _wave_interval(point[0], spikes, width_bits)

        return tighten(produce, bits).mid()

    return Field(
        name="time-wave",
        domain=Box(((0, 32),)),
        grid=Grid((1,)),
        modulus=LipschitzModulus(lipschitz, "sum of |d/dt exp(-a t) sin(w t)| <= a+w on each spike"),
        range_interval=(-limit, limit),
        evaluator=evaluate,
        continuity="lipschitz",
        certificate={
            "decays": [str(item) for item in TIME_DECAYS],
            "frequencies": [str(item) for item in TIME_FREQUENCIES],
            "kind": "time-wave",
            "spikes": list(spikes),
            "source": "pslm.neural.time_neurons._synthesize",
        },
        exact=False,
    )


def refuse_peak_count() -> None:
    """Local-maximum count is not a continuous function of the samples."""
    left = Fraction(-1)
    right = Fraction(0)

    def count(mid: Fraction) -> int:
        return 1 if left < mid >= right else 0

    positive = Fraction(1, 100)
    negative = Fraction(-1, 100)
    witness = {
        "distance": str(positive - negative),
        "outputs": [count(positive), count(negative)],
        "points": [str(positive), str(negative)],
        "predicate": "prev < value >= next",
    }
    if witness["outputs"] != [1, 0]:
        raise RuntimeError("peak witness did not jump")
    raise NotContinuous(
        "time_neurons.peak_count",
        "Counting strict local maxima jumps by 1 between rationals that can be arbitrarily close, "
        "so no finite Lipschitz constant exists on an interval. The wave value is continuous; this readout is not.",
        witness,
    )


def _hyper_coordinates(token: str) -> tuple[int, ...]:
    """The integer generator in ``pslm.neural.hyperfields._atom``. Signs are exact ``±1``."""
    value = 2166136261
    for char in token:
        value ^= ord(char)
        value = (value * 16777619) & 0xFFFFFFFF
    state = value or 1
    coords = []
    for _ in range(HYPER_DIM):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        coords.append(1 if state & 1 else -1)
    return tuple(coords)


def hyperfield_coordinate_field(token: str):
    """One bipolar vector as a field on the discrete index set ``{0, ..., 63}``."""
    coords = _hyper_coordinates(token)
    mapping = {index: Fraction(coords[index]) for index in range(HYPER_DIM)}
    return discrete_field(
        f"hyperfield:{token}",
        mapping,
        certificate={"kind": "hyperfield-coordinate", "source": "pslm.neural.hyperfields._atom", "token": token},
    )


def refuse_hyperfield_extension(token: str = "cat") -> None:
    coords = _hyper_coordinates(token)
    raise NotContinuous(
        "hyperfields.real_extension",
        "The hypervector atom is a discrete hash of a token string (FNV-1a then an LCG). "
        "It is continuous on the finite index set and it is not a function of a real variable. "
        "No Lipschitz extension to an interval is defined, and a step-function extension would be discontinuous.",
        {"coordinates_in": [-1, 1], "dimension": HYPER_DIM, "token": token, "first": coords[0]},
    )


def refuse_reservoir_code_extension() -> None:
    """A reservoir code bit is the sign of an integer linear form. Sign jumps at 0."""
    gap = Fraction(1, 50)
    witness = {
        "distance": str(gap),
        "outputs": [1, -1],
        "points": [str(gap / 2), str(-gap / 2)],
    }
    raise NotContinuous(
        "reservoir.code_bit",
        "Each code bit is the sign of a frozen integer form on the state. "
        "As a function of a real relaxation of that form it jumps from -1 to 1 at 0, "
        "so it has no finite Lipschitz constant. The readout scores live on the finite set of codes, "
        "which is a discrete-domain field. This refusal is the real-line extension.",
        witness,
    )


def score_constant_field(task: str, output: str, precision: int = 8) -> Field:
    """The continuum score of one fixed string, as a constant field. Constant, hence Lipschitz 0."""
    enclosure = continuum_score_interval(task, output, precision)
    if enclosure.width() / 2 > two_pow(-(precision + 2)):
        raise RuntimeError("continuum score enclosure is wider than its precision budget")
    midpoint = enclosure.mid()
    field = Field(
        name=f"continuum-score:{task}",
        domain=Box(((-1, 1),)),
        grid=Grid((1,)),
        modulus=LipschitzModulus(0, "a fixed string has a constant score"),
        range_interval=(enclosure.lo, enclosure.hi),
        evaluator=lambda _point, _n, midpoint=midpoint: midpoint,
        continuity="lipschitz",
        certificate={
            "hi": str(enclosure.hi),
            "kind": "continuum-score",
            "lo": str(enclosure.lo),
            "output": output,
            "precision": precision,
            "task": task,
        },
        exact=False,
    )
    return field
