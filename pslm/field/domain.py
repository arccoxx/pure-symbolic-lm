"""Domains for a computable field: a rational box, or a finite discrete set."""

from __future__ import annotations

from fractions import Fraction


class DomainError(ValueError):
    """A query is outside the field's domain."""


class Box:
    """Closed box in ``Q^n``. Bounds are inclusive."""

    kind = "box"

    def __init__(self, bounds: tuple[tuple[Fraction, Fraction], ...] | list[tuple[Fraction, Fraction]]):
        parsed = tuple((Fraction(lo), Fraction(hi)) for lo, hi in bounds)
        if not parsed:
            raise ValueError("a box needs at least one axis")
        for lo, hi in parsed:
            if lo > hi:
                raise ValueError(f"empty axis [{lo}, {hi}]")
        self.bounds = parsed
        self.dimension = len(parsed)

    def coerce(self, query) -> tuple[Fraction, ...]:
        if isinstance(query, (int, Fraction)):
            query = (query,)
        point = tuple(Fraction(item) for item in query)
        if len(point) != self.dimension:
            raise DomainError(f"expected {self.dimension} coordinates, got {len(point)}")
        return point

    def contains(self, point: tuple[Fraction, ...]) -> None:
        for value, (lo, hi) in zip(point, self.bounds):
            if value < lo or value > hi:
                raise DomainError(f"{value} is outside [{lo}, {hi}]")

    def diameter(self) -> Fraction:
        return max((hi - lo for lo, hi in self.bounds), default=Fraction(0))


class DiscreteDomain:
    """Finite set with the discrete metric: distance 0 or 1."""

    kind = "discrete"
    dimension = 0

    def __init__(self, points):
        ordered = tuple(points)
        if len(ordered) != len(set(ordered)):
            raise ValueError("discrete domain points must be unique")
        if not ordered:
            raise ValueError("discrete domain must be non-empty")
        self.points = ordered
        self._index = set(ordered)

    def coerce(self, query):
        if isinstance(query, list):
            query = tuple(query)
        return query

    def contains(self, point) -> None:
        if point not in self._index:
            raise DomainError(f"{point!r} is not a point of the discrete domain")

    def distance(self, left, right) -> int:
        if left == right:
            return 0
        return 1


class Grid:
    """Declared sample spacing. One positive rational per axis, or ``1`` on a discrete domain."""

    def __init__(self, spacing):
        if isinstance(spacing, (int, Fraction)):
            spacing = (spacing,)
        parsed = tuple(Fraction(step) for step in spacing)
        if not parsed or any(step <= 0 for step in parsed):
            raise ValueError("grid spacing must be positive")
        self.spacing = parsed

    def samples(self, domain, limit: int = 64) -> list:
        if domain.kind == "discrete":
            return list(domain.points[:limit])
        if len(self.spacing) != domain.dimension:
            raise DomainError("grid spacing rank does not match the box")
        axes = []
        for (lo, hi), step in zip(domain.bounds, self.spacing):
            axis = []
            cursor = lo
            while cursor <= hi and len(axis) < limit:
                axis.append(cursor)
                cursor += step
            if not axis or axis[-1] != hi:
                if len(axis) < limit:
                    axis.append(hi)
                elif axis:
                    axis[-1] = hi
            axes.append(axis)
        points = [()]
        for axis in axes:
            points = [prefix + (value,) for prefix in points for value in axis]
            if len(points) > limit:
                points = points[:limit]
                break
        return points
