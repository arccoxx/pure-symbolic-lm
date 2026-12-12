"""A field is a continuous function with a checkable modulus and an exact evaluator.

Invariant P, for every field in this module: if ``||q - r||`` is at most
``2^{-mu(n)}`` in the domain metric, then
``|eval(q, n) - eval(r, n)| <= 2^{-n}``.

On a box the metric is ``L^∞``. On a finite set it is the discrete metric, so
the inequality is required only when ``q`` and ``r`` are the same point.
``eval`` returns a :class:`fractions.Fraction`.
"""

from __future__ import annotations

from fractions import Fraction

from pslm.field.arithmetic import ceil_log2
from pslm.field.domain import Box, DiscreteDomain, DomainError, Grid
from pslm.field.modulus import ComposedModulus, DiscreteModulus, LipschitzModulus, MaxShiftModulus


class Field:
    def __init__(
        self,
        *,
        name: str,
        domain,
        grid: Grid,
        modulus,
        range_interval: tuple[Fraction, Fraction],
        evaluator,
        continuity: str,
        certificate: dict,
        exact: bool,
    ):
        lo, hi = Fraction(range_interval[0]), Fraction(range_interval[1])
        if lo > hi:
            raise ValueError("range enclosure is empty")
        self.name = name
        self.domain = domain
        self.grid = grid
        self.modulus = modulus
        self.range = (lo, hi)
        self._evaluator = evaluator
        self.continuity = continuity
        self.certificate = certificate
        self.exact = exact

    def mu(self, n: int) -> int:
        return int(self.modulus.mu(int(n)))

    def eval(self, q, n: int) -> Fraction:
        point = self.domain.coerce(q)
        self.domain.contains(point)
        value = self._evaluator(point, int(n))
        if not isinstance(value, Fraction):
            value = Fraction(value)
        return value

    def eval_abs_bound(self) -> Fraction:
        """A bound on ``|eval|`` used to derive product moduli. The ``+1`` covers approximation slack."""
        lo, hi = self.range
        return max(abs(lo), abs(hi)) + 1

    def check_modulus(self) -> None:
        self.modulus.check()


def _range_add(left: tuple[Fraction, Fraction], right: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return left[0] + right[0], left[1] + right[1]


def _range_scale(interval: tuple[Fraction, Fraction], factor: Fraction) -> tuple[Fraction, Fraction]:
    a = factor * interval[0]
    b = factor * interval[1]
    return (a, b) if a <= b else (b, a)


def _range_mul(left: tuple[Fraction, Fraction], right: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    products = (
        left[0] * right[0],
        left[0] * right[1],
        left[1] * right[0],
        left[1] * right[1],
    )
    return min(products), max(products)


def _require_same_domain(left: Field, right: Field) -> None:
    if left.domain.kind != right.domain.kind:
        raise TypeError("pointwise algebra needs two domains of the same kind")
    if left.domain.kind == "box" and left.domain.bounds != right.domain.bounds:
        raise TypeError("pointwise algebra needs the same box")
    if left.domain.kind == "discrete" and left.domain.points != right.domain.points:
        raise TypeError("pointwise algebra needs the same discrete points")


def _finer_grid(left: Grid, right: Grid) -> Grid:
    if len(left.spacing) != len(right.spacing):
        return left
    return Grid(tuple(min(a, b) for a, b in zip(left.spacing, right.spacing)))


def constant_field(name: str, value: Fraction, domain=None, spacing: Fraction | None = None) -> Field:
    value = Fraction(value)
    box = domain if domain is not None else Box(((-1, 1),))
    step = Fraction(spacing) if spacing is not None else Fraction(1)
    if box.kind == "box":
        grid = Grid(tuple(step for _ in range(box.dimension)))
    else:
        grid = Grid((1,))

    def evaluate(_point, _n: int) -> Fraction:
        return value

    return Field(
        name=name,
        domain=box,
        grid=grid,
        modulus=LipschitzModulus(0, "constant function"),
        range_interval=(value, value),
        evaluator=evaluate,
        continuity="lipschitz",
        certificate={"kind": "constant", "value": str(value)},
        exact=True,
    )


def affine_field(
    slope: Fraction,
    intercept: Fraction = 0,
    lo: Fraction = -1,
    hi: Fraction = 1,
    name: str = "affine",
    spacing: Fraction = Fraction(1, 8),
) -> Field:
    """``slope * x + intercept`` on a closed interval. Exact on rationals. Lipschitz constant ``|slope|``."""
    slope = Fraction(slope)
    intercept = Fraction(intercept)
    lo, hi = Fraction(lo), Fraction(hi)
    image = _range_scale((lo, hi), slope)
    image = (image[0] + intercept, image[1] + intercept)

    def evaluate(point, _n: int) -> Fraction:
        return slope * point[0] + intercept

    return Field(
        name=name,
        domain=Box(((lo, hi),)),
        grid=Grid((spacing,)),
        modulus=LipschitzModulus(abs(slope), "derivative of a degree-1 polynomial is the slope"),
        range_interval=image,
        evaluator=evaluate,
        continuity="lipschitz",
        certificate={"intercept": str(intercept), "kind": "affine", "slope": str(slope)},
        exact=True,
    )


def coordinate_field(bounds, index: int, name: str | None = None, spacing: Fraction = Fraction(1, 8)) -> Field:
    """Projection onto one axis of a box. Lipschitz constant 1 in the ``L^∞`` metric."""
    box = Box(tuple((Fraction(lo), Fraction(hi)) for lo, hi in bounds))
    if not 0 <= index < box.dimension:
        raise DomainError(f"axis {index} is outside dimension {box.dimension}")
    lo, hi = box.bounds[index]

    def evaluate(point, _n: int) -> Fraction:
        return point[index]

    return Field(
        name=name or f"coordinate-{index}",
        domain=box,
        grid=Grid(tuple(spacing for _ in range(box.dimension))),
        modulus=LipschitzModulus(1, "a coordinate changes by at most the L-infinity distance"),
        range_interval=(lo, hi),
        evaluator=evaluate,
        continuity="lipschitz",
        certificate={"axis": index, "kind": "coordinate"},
        exact=True,
    )


def discrete_field(name: str, mapping: dict, certificate: dict | None = None) -> Field:
    """Exact table on a finite set. Continuous in the discrete metric."""
    if not mapping:
        raise ValueError("a discrete field needs at least one point")
    points = tuple(sorted(mapping, key=repr))
    table = {point: Fraction(mapping[point]) for point in points}
    values = tuple(table.values())

    def evaluate(point, _n: int) -> Fraction:
        return table[point]

    return Field(
        name=name,
        domain=DiscreteDomain(points),
        grid=Grid((1,)),
        modulus=DiscreteModulus(len(points)),
        range_interval=(min(values), max(values)),
        evaluator=evaluate,
        continuity="discrete",
        certificate=certificate or {"kind": "discrete-table", "points": len(points)},
        exact=True,
    )


def add(left: Field, right: Field) -> Field:
    _require_same_domain(left, right)

    def evaluate(point, n: int) -> Fraction:
        return left.eval(point, n + 1) + right.eval(point, n + 1)

    return Field(
        name=f"({left.name}+{right.name})",
        domain=left.domain,
        grid=_finer_grid(left.grid, right.grid),
        modulus=MaxShiftModulus(((left.modulus, 1), (right.modulus, 1)), "mu(n)=max(mu_f(n+1), mu_g(n+1))"),
        range_interval=_range_add(left.range, right.range),
        evaluator=evaluate,
        continuity=left.continuity,
        certificate={"kind": "add", "left": left.name, "right": right.name},
        exact=left.exact and right.exact,
    )


def scale(field: Field, factor: Fraction | int) -> Field:
    factor = Fraction(factor)
    if factor == 0:
        return constant_field(f"0*{field.name}", 0, field.domain, field.grid.spacing[0])

    shift = ceil_log2(abs(factor))

    def evaluate(point, n: int) -> Fraction:
        return factor * field.eval(point, n + shift)

    return Field(
        name=f"({factor})*({field.name})",
        domain=field.domain,
        grid=field.grid,
        modulus=MaxShiftModulus(((field.modulus, shift),), f"scale by {factor}: evaluate at n+{shift}"),
        range_interval=_range_scale(field.range, factor),
        evaluator=evaluate,
        continuity=field.continuity,
        certificate={"factor": str(factor), "kind": "scale", "of": field.name},
        exact=field.exact,
    )


def multiply(left: Field, right: Field) -> Field:
    """Pointwise product. The shift is ``ceil(log2(B_f + B_g))`` from the eval bounds."""
    _require_same_domain(left, right)
    bound = left.eval_abs_bound() + right.eval_abs_bound()
    shift = ceil_log2(bound) if bound > 0 else 0

    def evaluate(point, n: int) -> Fraction:
        return left.eval(point, n + shift) * right.eval(point, n + shift)

    return Field(
        name=f"({left.name}*{right.name})",
        domain=left.domain,
        grid=_finer_grid(left.grid, right.grid),
        modulus=MaxShiftModulus(
            ((left.modulus, shift), (right.modulus, shift)),
            "pointwise product: each factor is read at n+ceil(log2(Bf+Bg))",
        ),
        range_interval=_range_mul(left.range, right.range),
        evaluator=evaluate,
        continuity=left.continuity,
        certificate={"kind": "product", "left": left.name, "right": right.name, "shift": shift},
        exact=left.exact and right.exact,
    )


def _clamp(point: tuple[Fraction, ...], box: Box) -> tuple[Fraction, ...]:
    clamped = []
    for value, (lo, hi) in zip(point, box.bounds):
        if value < lo:
            value = lo
        elif value > hi:
            value = hi
        clamped.append(value)
    return tuple(clamped)


def compose(outer: Field, inner: Field) -> Field:
    """``outer ∘ inner``. ``mu(n) = mu_inner(mu_outer(n))``.

    Coordinate projection onto a box is non-expansive, so an inner value that
    falls slightly outside the outer box is clamped before ``outer.eval``.
    """
    if outer.domain.kind != "box" or outer.domain.dimension != 1:
        raise TypeError("the outer field of a composition is a scalar field on a box")
    if inner.domain.kind != "box":
        raise TypeError("composition of a discrete field is not given a fake real modulus")

    def evaluate(point, n: int) -> Fraction:
        precision = outer.mu(n)
        value = inner.eval(point, precision)
        return outer.eval(_clamp((value,), outer.domain), n)

    return Field(
        name=f"({outer.name}∘{inner.name})",
        domain=inner.domain,
        grid=inner.grid,
        modulus=ComposedModulus(outer.modulus, inner.modulus),
        range_interval=outer.range,
        evaluator=evaluate,
        continuity="lipschitz",
        certificate={"inner": inner.name, "kind": "composition", "outer": outer.name},
        exact=False,
    )


def curry(field: Field, fixed: dict[int, Fraction]) -> Field:
    """Fix some coordinates at exact rationals. The same modulus stays valid: those axes contribute distance 0."""
    if field.domain.kind != "box":
        raise TypeError("curry is for a box domain")
    if not fixed:
        raise ValueError("curry needs at least one fixed coordinate")
    frozen = {int(index): Fraction(value) for index, value in fixed.items()}
    for index, value in frozen.items():
        if not 0 <= index < field.domain.dimension:
            raise DomainError(f"axis {index} is outside the domain")
        lo, hi = field.domain.bounds[index]
        if value < lo or value > hi:
            raise DomainError(f"fixed value {value} is outside axis {index}")
    free = tuple(index for index in range(field.domain.dimension) if index not in frozen)
    if not free:
        only = constant_field(
            f"curry({field.name})",
            field.eval(tuple(frozen[index] for index in range(field.domain.dimension)), 1),
        )
        return only
    bounds = tuple(field.domain.bounds[index] for index in free)
    spacing = tuple(field.grid.spacing[index] for index in free)

    def evaluate(point, n: int) -> Fraction:
        full = [frozen[index] if index in frozen else point[free.index(index)] for index in range(field.domain.dimension)]
        return field.eval(tuple(full), n)

    return Field(
        name=f"curry({field.name})",
        domain=Box(bounds),
        grid=Grid(spacing),
        modulus=field.modulus,
        range_interval=field.range,
        evaluator=evaluate,
        continuity=field.continuity,
        certificate={"fixed": {str(k): str(v) for k, v in frozen.items()}, "kind": "curry", "of": field.name},
        exact=field.exact,
    )


def independent_sum(left: Field, right: Field) -> Field:
    """``h(x, y) = f(x) + g(y)`` on the product of two boxes."""
    if left.domain.kind != "box" or right.domain.kind != "box":
        raise TypeError("the product domain is a product of boxes")
    bounds = left.domain.bounds + right.domain.bounds
    split = left.domain.dimension

    def evaluate(point, n: int) -> Fraction:
        return left.eval(point[:split], n + 1) + right.eval(point[split:], n + 1)

    return Field(
        name=f"({left.name}⊕{right.name})",
        domain=Box(bounds),
        grid=Grid(left.grid.spacing + right.grid.spacing),
        modulus=MaxShiftModulus(
            ((left.modulus, 1), (right.modulus, 1)),
            "product domain: each factor is read at precision n+1",
        ),
        range_interval=_range_add(left.range, right.range),
        evaluator=evaluate,
        continuity="lipschitz",
        certificate={"kind": "independent-sum", "left": left.name, "right": right.name},
        exact=left.exact and right.exact,
    )
