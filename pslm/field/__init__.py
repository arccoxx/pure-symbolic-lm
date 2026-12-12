"""Computable fields: a domain, a grid, a modulus, and an exact evaluator.

The symbolic core does not import this package. Neural code is not imported
on the guarantee path.
"""

from pslm.field.decide import Decision, decide, decide_intervals
from pslm.field.domain import Box, DiscreteDomain, DomainError, Grid
from pslm.field.field import (
    Field,
    add,
    affine_field,
    compose,
    constant_field,
    coordinate_field,
    curry,
    discrete_field,
    independent_sum,
    multiply,
    scale,
)
from pslm.field.kernels import NotContinuous
from pslm.field.modulus import DiscreteModulus, LipschitzModulus

__all__ = [
    "Box",
    "Decision",
    "DiscreteDomain",
    "DiscreteModulus",
    "DomainError",
    "Field",
    "Grid",
    "LipschitzModulus",
    "NotContinuous",
    "add",
    "affine_field",
    "compose",
    "constant_field",
    "coordinate_field",
    "curry",
    "decide",
    "decide_intervals",
    "discrete_field",
    "independent_sum",
    "multiply",
    "scale",
]
