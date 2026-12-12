"""Checkable moduli of continuity.

``mu(n)`` is an input precision: ``||q - x||_∞ <= 2^{-mu(n)}`` is the
hypothesis of the field guarantee. A larger ``mu`` is a stronger demand on
the query and is always a valid modulus when a smaller one is.
"""

from __future__ import annotations

from fractions import Fraction

from pslm.field.arithmetic import ceil_log2, two_pow


class ModulusError(ValueError):
    """A modulus object failed its internal check."""


class Modulus:
    def mu(self, n: int) -> int:
        raise NotImplementedError

    def as_dict(self) -> dict:
        raise NotImplementedError

    def check(self, up_to: int = 16) -> None:
        previous = self.mu(0)
        for n in range(1, up_to + 1):
            current = self.mu(n)
            if current < previous:
                raise ModulusError(f"mu decreased at precision {n}: {previous} -> {current}")
            previous = current


class LipschitzModulus(Modulus):
    """``|f(q) - f(x)| <= L ||q - x||_∞``.

    The ``+2`` in ``mu`` leaves ``2^{-(n+2)}`` for the variation of ``f`` and
    the same budget at each endpoint for ``|eval(q, n) - eval(r, n)|``, so
    three pieces of ``2^{-(n+2)}`` sum to at most ``2^{-n}``.
    """

    def __init__(self, lipschitz: Fraction, derivation: str):
        lipschitz = Fraction(lipschitz)
        if lipschitz < 0:
            raise ValueError("a Lipschitz constant is non-negative")
        self.lipschitz = lipschitz
        self.derivation = derivation

    def mu(self, n: int) -> int:
        n = int(n)
        if self.lipschitz == 0:
            return 0
        return n + 2 + ceil_log2(self.lipschitz)

    def as_dict(self) -> dict:
        return {
            "derivation": self.derivation,
            "kind": "lipschitz",
            "lipschitz": [self.lipschitz.numerator, self.lipschitz.denominator],
            "norm": "linf",
        }

    def check(self, up_to: int = 16) -> None:
        super().check(up_to)
        for n in range(0, up_to + 1):
            if self.lipschitz == 0:
                if self.mu(n) != 0:
                    raise ModulusError("a zero Lipschitz constant has mu 0")
                continue
            if self.lipschitz * two_pow(-self.mu(n)) > two_pow(-(n + 2)):
                raise ModulusError("Lipschitz modulus does not meet the 2^{-(n+2)} budget")


class DiscreteModulus(Modulus):
    """Finite table. Distance ``<= 1/2`` forces the query to be the point itself."""

    def __init__(self, table_size: int):
        if table_size < 1:
            raise ValueError("a discrete modulus needs a non-empty table")
        self.table_size = int(table_size)

    def mu(self, n: int) -> int:
        del n
        return 1

    def as_dict(self) -> dict:
        return {"kind": "discrete-table", "table_size": self.table_size}


class MaxShiftModulus(Modulus):
    """``mu(n) = max_i part_i.mu(n + shift_i)``. This is how add, scale, and product are derived."""

    def __init__(self, parts: tuple[tuple[Modulus, int], ...], derivation: str):
        if not parts:
            raise ValueError("a derived modulus needs at least one part")
        self.parts = parts
        self.derivation = derivation

    def mu(self, n: int) -> int:
        n = int(n)
        return max(part.mu(n + shift) for part, shift in self.parts)

    def as_dict(self) -> dict:
        return {
            "derivation": self.derivation,
            "kind": "max-shift",
            "parts": [part.as_dict() | {"shift": shift} for part, shift in self.parts],
        }


class ComposedModulus(Modulus):
    """``mu(n) = inner.mu(outer.mu(n))``."""

    def __init__(self, outer: Modulus, inner: Modulus):
        self.outer = outer
        self.inner = inner

    def mu(self, n: int) -> int:
        return self.inner.mu(self.outer.mu(int(n)))

    def as_dict(self) -> dict:
        return {
            "derivation": "mu_inner(mu_outer(n))",
            "inner": self.inner.as_dict(),
            "kind": "composition",
            "outer": self.outer.as_dict(),
        }
