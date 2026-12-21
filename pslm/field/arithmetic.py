"""Exact interval arithmetic for the field guarantee path.

No binary floating point. Every enclosure is a pair of :class:`fractions.Fraction`
endpoints. Series remainders are rational bounds, not sampled errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache


class PrecisionError(RuntimeError):
    """A requested enclosure did not shrink to its error budget."""


def two_pow(k: int) -> Fraction:
    """``2**k`` as a rational. ``k`` may be negative."""
    if k >= 0:
        return Fraction(1 << k)
    return Fraction(1, 1 << -k)


def floor_fraction(value: Fraction) -> int:
    return value.numerator // value.denominator


def ceil_fraction(value: Fraction) -> int:
    numer, denom = value.numerator, value.denominator
    if numer >= 0:
        return (numer + denom - 1) // denom
    return -((-numer) // denom)


def ceil_log2(value: Fraction) -> int:
    """Least integer ``k`` with ``2**k >= value``. ``value`` must be positive."""
    value = Fraction(value)
    if value <= 0:
        raise ValueError("ceil_log2 requires a positive rational")
    k = value.numerator.bit_length() - value.denominator.bit_length()
    while two_pow(k) < value:
        k += 1
    while two_pow(k - 1) >= value:
        k -= 1
    return k


def snap_dyadic(interval: Interval, bits: int) -> Interval:
    """A coarser enclosure whose endpoints are multiples of ``2^{-(bits+8)}``.

    The true value stays inside. Later arithmetic then multiplies small integers
    instead of the unreduced series denominators.
    """
    guard = max(int(bits), 1) + 8
    if guard > 4096:
        raise PrecisionError("dyadic snap precision is too large")
    scale = 1 << guard
    lo = floor_fraction(interval.lo * scale)
    hi = ceil_fraction(interval.hi * scale)
    if hi < lo:
        hi = lo
    return Interval(Fraction(lo, scale), Fraction(hi, scale))


def nearest_int(value: Fraction) -> int:
    """Nearest integer. Halves go away from zero."""
    value = Fraction(value)
    if value >= 0:
        return floor_fraction(value + Fraction(1, 2))
    return -floor_fraction(-value + Fraction(1, 2))


@dataclass(frozen=True)
class Interval:
    """Closed rational interval. ``lo <= hi``."""

    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        lo = Fraction(self.lo)
        hi = Fraction(self.hi)
        if lo > hi:
            raise ValueError(f"empty interval [{lo}, {hi}]")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    def width(self) -> Fraction:
        return self.hi - self.lo

    def mid(self) -> Fraction:
        return (self.lo + self.hi) / 2

    def magnitude(self) -> Fraction:
        return max(abs(self.lo), abs(self.hi))

    def contains_value(self, value: Fraction) -> bool:
        value = Fraction(value)
        return self.lo <= value <= self.hi

    def inv(self) -> Interval:
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError("interval contains zero")
        return Interval(1 / self.hi, 1 / self.lo)

    def __neg__(self) -> Interval:
        return Interval(-self.hi, -self.lo)

    def __add__(self, other: Interval | Fraction | int) -> Interval:
        other = _as_interval(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __radd__(self, other: Interval | Fraction | int) -> Interval:
        return self + other

    def __sub__(self, other: Interval | Fraction | int) -> Interval:
        return self + (-_as_interval(other))

    def __rsub__(self, other: Interval | Fraction | int) -> Interval:
        return _as_interval(other) - self

    def __mul__(self, other: Interval | Fraction | int) -> Interval:
        other = _as_interval(other)
        products = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return Interval(min(products), max(products))

    def __rmul__(self, other: Interval | Fraction | int) -> Interval:
        return self * other

    def __truediv__(self, other: Interval | Fraction | int) -> Interval:
        return self * _as_interval(other).inv()

    def __rtruediv__(self, other: Interval | Fraction | int) -> Interval:
        return _as_interval(other) / self


def _as_interval(value: Interval | Fraction | int) -> Interval:
    if isinstance(value, Interval):
        return value
    number = Fraction(value)
    return Interval(number, number)


def _arctan_positive(x: Fraction, terms: int) -> Interval:
    """Alternating arctan series on ``(0, 1]``. The next term bounds the remainder."""
    if not (0 < x <= 1):
        raise ValueError("arctan series expects 0 < x <= 1")
    total = Fraction(0)
    power = x
    square = x * x
    sign = 1
    for k in range(terms):
        total += sign * power / (2 * k + 1)
        sign = -sign
        power *= square
    next_magnitude = power / (2 * terms + 1)
    if sign > 0:
        return Interval(total, total + next_magnitude)
    return Interval(total - next_magnitude, total)


@lru_cache(maxsize=64)
def pi_interval(bits: int) -> Interval:
    """Machin enclosure ``pi = 16 arctan(1/5) - 4 arctan(1/239)``."""
    bits = max(int(bits), 8)
    # (1/5)^{2k+1} drops below 2^{-bits} well before this many terms.
    terms = max(8, bits // 2 + 4)
    pi = 16 * _arctan_positive(Fraction(1, 5), terms) - 4 * _arctan_positive(Fraction(1, 239), terms)
    pi = snap_dyadic(pi, bits + 8)
    if pi.width() > two_pow(-bits):
        raise PrecisionError(f"pi enclosure width {pi.width()} exceeds 2^{-bits}")
    return pi


def sqrt_fraction(value: Fraction, bits: int) -> Interval:
    """Positive square root. ``min(y, x/y) <= sqrt(x) <= max(y, x/y)`` for ``y > 0``."""
    value = Fraction(value)
    if value < 0:
        raise ValueError("square root of a negative rational")
    if value == 0:
        return Interval(0, 0)
    shift = value.numerator.bit_length() - value.denominator.bit_length()
    if shift >= 0:
        guess = Fraction(1 << (shift // 2 + 1))
    else:
        guess = Fraction(1, 1 << ((-shift) // 2 + 1))
    target = two_pow(-max(int(bits), 1))
    for _ in range(max(int(bits), 1) + 8):
        guess = (guess + value / guess) / 2
        lower = min(guess, value / guess)
        upper = max(guess, value / guess)
        if upper - lower <= target:
            return snap_dyadic(Interval(lower, upper), bits)
    lower = min(guess, value / guess)
    upper = max(guess, value / guess)
    return snap_dyadic(Interval(lower, upper), bits)


def sqrt_interval(value: Interval, bits: int) -> Interval:
    if value.lo < 0:
        raise ValueError("square root of an interval that meets negatives")
    lower = sqrt_fraction(value.lo, bits).lo
    upper = sqrt_fraction(value.hi, bits).hi
    return Interval(lower, upper)


@lru_cache(maxsize=4096)
def exp_fraction(value: Fraction, bits: int) -> Interval:
    """``exp(value)`` with a geometric tail bound."""
    value = Fraction(value)
    bits = int(bits)
    if value < 0:
        return snap_dyadic(Interval(1, 1) / exp_fraction(-value, bits + 2), bits)
    if value == 0:
        return Interval(1, 1)
    total = Fraction(1)
    term = Fraction(1)
    target = two_pow(-max(bits, 1))
    n = 0
    while n <= 10000:
        n += 1
        term *= value / n
        total += term
        if n + 1 > value and term <= target:
            rest = term * value / (n + 1 - value)
            return snap_dyadic(Interval(total, total + rest), bits)
    raise PrecisionError(f"exp({value}) did not converge")


def _series_at_point(angle: Fraction, bits: int, kind: str) -> Interval:
    """Taylor enclosure at one rational. ``|sin'|`` and ``|cos'|`` are at most 1, applied by the caller."""
    angle = Fraction(angle)
    target = two_pow(-(max(int(bits), 1) + 2))
    if kind == "cos":
        total = Fraction(1)
        term = Fraction(1)
        degree = 0
    elif kind == "sin":
        total = angle
        term = angle
        degree = 1
    else:
        raise ValueError(kind)
    square = angle * angle
    for _ in range(120):
        term = term * (-square) / ((degree + 1) * (degree + 2))
        total += term
        degree += 2
        magnitude = abs(term)
        ratio = square / ((degree + 1) * (degree + 2))
        if magnitude <= target and ratio < 1:
            rest = magnitude * ratio / (1 - ratio)
            return Interval(total - rest, total + rest)
    raise PrecisionError(f"{kind} series did not converge at {angle}")


def _trig_from_reduction(value: Fraction, bits: int, kind: str) -> Interval:
    reduced = reduce_mod_two_pi(value, bits + 4)
    # |sin(x) - sin(m)| <= |x - m| and the same bound holds for cos, since both derivatives are at most 1.
    center = _series_at_point(reduced.mid(), bits + 4, kind)
    slack = reduced.width() / 2
    return snap_dyadic(Interval(center.lo - slack, center.hi + slack), bits)


def reduce_mod_two_pi(value: Fraction, bits: int) -> Interval:
    """An interval of width about ``2^{-bits}`` containing ``value - 2*pi*k``."""
    value = Fraction(value)
    pi = pi_interval(bits + 32)
    two_pi = pi + pi
    if value >= 0:
        quotient = Interval(value / two_pi.hi, value / two_pi.lo)
    elif value < 0:
        quotient = Interval(value / two_pi.lo, value / two_pi.hi)
    else:
        quotient = Interval(0, 0)
    k = nearest_int(quotient.mid())
    reduced = Interval(value, value) - two_pi * k
    guard = 0
    while reduced.lo > pi.hi and guard < 6:
        k += 1
        reduced = Interval(value, value) - two_pi * k
        guard += 1
    while reduced.hi < -pi.hi and guard < 12:
        k -= 1
        reduced = Interval(value, value) - two_pi * k
        guard += 1
    if reduced.magnitude() > 4:
        raise PrecisionError(f"angle reduction left [{reduced.lo}, {reduced.hi}]")
    return reduced


@lru_cache(maxsize=4096)
def cos_fraction(value: Fraction, bits: int) -> Interval:
    return _trig_from_reduction(Fraction(value), int(bits), "cos")


@lru_cache(maxsize=4096)
def sin_fraction(value: Fraction, bits: int) -> Interval:
    return _trig_from_reduction(Fraction(value), int(bits), "sin")


def tighten(producer, bits: int, rounds: int = 8) -> Interval:
    """Call ``producer(bits)`` until the midpoint error is at most ``2^{-bits}``."""
    bits = max(int(bits), 1)
    extra = 0
    interval = producer(bits)
    target = two_pow(-bits)
    while interval.width() / 2 > target:
        extra += 8
        if extra > 8 * rounds:
            raise PrecisionError(f"enclosure stayed wider than 2^{-bits}")
        interval = producer(bits + extra)
    return interval
