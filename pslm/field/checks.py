"""Property checks for invariant P. The sampler is deterministic for a fixed seed."""

from __future__ import annotations

import random
from fractions import Fraction

from pslm.field.arithmetic import ceil_fraction, floor_fraction, two_pow
from pslm.field.field import (
    Field,
    add,
    affine_field,
    compose,
    coordinate_field,
    curry,
    independent_sum,
    multiply,
    scale,
)
from pslm.field.kernels import heat_kernel_field, hyperfield_coordinate_field, time_wave_field

PROBE_SEED = 20261208


def _rand_fraction(rng: random.Random, lo: Fraction, hi: Fraction, bits: int) -> Fraction:
    scale = 1 << bits
    lo_i = ceil_fraction(lo * scale)
    hi_i = floor_fraction(hi * scale)
    if lo_i > hi_i:
        if lo <= 0 <= hi:
            return Fraction(0)
        return lo
    return Fraction(rng.randrange(lo_i, hi_i + 1), scale)


def _distance(field: Field, left, right) -> Fraction:
    if field.domain.kind == "discrete":
        return Fraction(field.domain.distance(left, right))
    return max(abs(a - b) for a, b in zip(left, right))


def sample_pair(field: Field, rng: random.Random, n: int):
    """Two domain points at distance at most ``2^{-mu(n)}``."""
    radius = two_pow(-field.mu(n))
    if field.domain.kind == "discrete":
        point = field.domain.points[rng.randrange(len(field.domain.points))]
        return point, point
    bits = max(8, field.mu(n) + 4)
    query = tuple(_rand_fraction(rng, lo, hi, bits) for lo, hi in field.domain.bounds)
    other = []
    for value, (lo, hi) in zip(query, field.domain.bounds):
        delta = _rand_fraction(rng, -radius, radius, bits)
        moved = value + delta
        if moved < lo:
            moved = lo
        elif moved > hi:
            moved = hi
        other.append(moved)
    return query, tuple(other)


def boundary_pairs(field: Field, n: int) -> list:
    """Corners of a box, paired with a point one modulus-step inward."""
    if field.domain.kind != "box":
        return []
    radius = two_pow(-field.mu(n))
    pairs = []
    dimension = field.domain.dimension
    for mask in range(1 << dimension):
        corner = []
        inward = []
        for axis in range(dimension):
            lo, hi = field.domain.bounds[axis]
            at_hi = bool(mask & (1 << axis))
            value = hi if at_hi else lo
            moved = value - radius if at_hi else value + radius
            if moved < lo:
                moved = lo
            if moved > hi:
                moved = hi
            corner.append(value)
            inward.append(moved)
        pair = (tuple(corner), tuple(inward))
        if _distance(field, pair[0], pair[1]) <= radius:
            pairs.append(pair)
    return pairs


def holds(field: Field, left, right, n: int) -> bool:
    radius = two_pow(-field.mu(n))
    if _distance(field, left, right) > radius:
        raise AssertionError("pair is outside the modulus radius")
    gap = abs(field.eval(left, n) - field.eval(right, n))
    return gap <= two_pow(-n)


def probe(field: Field, seed: int, trials: int, precisions: tuple[int, ...]) -> dict:
    rng = random.Random(seed)
    passed = 0
    total = 0
    failures = []
    for precision in precisions:
        for _ in range(trials):
            left, right = sample_pair(field, rng, precision)
            total += 1
            if holds(field, left, right, precision):
                passed += 1
            else:
                failures.append({"n": precision, "left": _show(left), "right": _show(right)})
        for left, right in boundary_pairs(field, precision):
            total += 1
            if holds(field, left, right, precision):
                passed += 1
            else:
                failures.append({"boundary": True, "n": precision, "left": _show(left), "right": _show(right)})
    return {"failures": failures, "field": field.name, "passed": passed, "total": total}


def _show(point) -> str:
    if isinstance(point, tuple) and point and isinstance(point[0], Fraction):
        return "(" + ", ".join(str(item) for item in point) + ")"
    return repr(point)


def algebra_fields() -> list[Field]:
    """Exact fields and the continuous seeds, plus every algebra constructor."""
    base = affine_field(1, 0, name="id")
    half = scale(base, Fraction(1, 2))
    heat = heat_kernel_field()
    curved = curry(heat, {1: Fraction(0)})
    return [
        base,
        half,
        add(base, base),
        multiply(base, base),
        compose(base, half),
        curry(coordinate_field(((-1, 1), (-1, 1)), 0), {1: Fraction(0)}),
        independent_sum(base, affine_field(Fraction(1, 3), Fraction(1, 7), name="line")),
        heat,
        scale(heat, Fraction(1, 2)),
        add(heat, heat),
        compose(base, curved),
        time_wave_field((1,)),
        hyperfield_coordinate_field("cat"),
    ]


def probe_library(seed: int = PROBE_SEED, trials: int = 8, precisions: tuple[int, ...] = (2, 5)) -> dict:
    passed = 0
    total = 0
    failures = []
    for field in algebra_fields():
        field.check_modulus()
        report = probe(field, seed, trials, precisions)
        passed += report["passed"]
        total += report["total"]
        failures.extend({"field": field.name, **item} for item in report["failures"])
    return {"failures": failures, "passed": passed, "total": total}
