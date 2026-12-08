"""Chomsky tiers. Regular is implemented. The others are not faked.

Type-3 (regular) is the Mealy transducer. Type-2 (context-free) is the
pushdown interface and its one-stack machine. Type-1 (context-sensitive) and
type-0 (recursively enumerable) are registered and raise NotImplementedError.
"""

from __future__ import annotations

import enum

from .stack import PushdownTransducer
from .table import MealyTransducer

_CONTEXT_SENSITIVE = (
    "Chomsky tier context-sensitive (type-1) is declared and not implemented. "
    "The transcriptor architecture does not run a linear-bounded tier. "
    "Refusing to fake a linear-bounded automaton."
)
_RECURSIVELY_ENUMERABLE = (
    "Chomsky tier recursively-enumerable (type-0) is declared and not implemented. "
    "In the transcriptor architecture this is the unrestricted Diophantine tier (MRDP); "
    "it is not run, and a bounded search is not faked here. "
    "Refusing to fake a Turing machine."
)


class Tier(enum.Enum):
    REGULAR = "regular"
    CONTEXT_FREE = "context-free"
    CONTEXT_SENSITIVE = "context-sensitive"
    RECURSIVELY_ENUMERABLE = "recursively-enumerable"


TIER_REGISTRY = {
    Tier.REGULAR: {
        "status": "implemented",
        "chomsky_type": 3,
        "factory": MealyTransducer,
        "message": "",
    },
    Tier.CONTEXT_FREE: {
        "status": "interface",
        "chomsky_type": 2,
        "factory": PushdownTransducer,
        "message": "",
    },
    Tier.CONTEXT_SENSITIVE: {
        "status": "refused",
        "chomsky_type": 1,
        "factory": None,
        "message": _CONTEXT_SENSITIVE,
    },
    Tier.RECURSIVELY_ENUMERABLE: {
        "status": "refused",
        "chomsky_type": 0,
        "factory": None,
        "message": _RECURSIVELY_ENUMERABLE,
    },
}


# The architecture's name for the unrestricted tier. Same refusal as type-0.
DIOPHANTINE = Tier.RECURSIVELY_ENUMERABLE


def instantiate(tier: Tier, *args, **kwargs):
    """Build the device for a tier, or refuse the tier."""
    if not isinstance(tier, Tier):
        raise TypeError(f"unknown tier {tier!r}; expected a Tier")
    entry = TIER_REGISTRY[tier]
    factory = entry["factory"]
    if factory is None:
        raise NotImplementedError(entry["message"])
    return factory(*args, **kwargs)
