"""Transcriptor core: finite alphabets, Mealy transducers, composition, Chomsky tiers.

Pure Python. Standard library only. This package is the runtime copy.
"""

from .alphabet import Alphabet, Symbol
from .compose import compose, pair_state
from .stack import PushdownTransducer, Stack
from .table import MealyTransducer
from .tiers import TIER_REGISTRY, Tier, instantiate

__all__ = [
    "Alphabet",
    "MealyTransducer",
    "PushdownTransducer",
    "Stack",
    "Symbol",
    "TIER_REGISTRY",
    "Tier",
    "compose",
    "instantiate",
    "pair_state",
]
