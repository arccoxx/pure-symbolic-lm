"""Transcriptor core: finite alphabets, Mealy transducers, composition, Chomsky tiers.

Pure Python. Standard library only. This package is the runtime copy.
"""

from .alphabet import Alphabet, Symbol
from .compose import compose, compose_pushdown, pair_state
from .examples import all_bits, bounded_caesar_pairs, caesar, depth_bounded_brackets, hex_shift, nested_brackets, parity
from .stack import PushdownTransducer, Stack
from .table import MealyTransducer, Run
from .tiers import DIOPHANTINE, TIER_REGISTRY, Tier, instantiate

__all__ = [
    "Alphabet",
    "DIOPHANTINE",
    "MealyTransducer",
    "PushdownTransducer",
    "Run",
    "Stack",
    "Symbol",
    "TIER_REGISTRY",
    "Tier",
    "all_bits",
    "bounded_caesar_pairs",
    "caesar",
    "compose",
    "compose_pushdown",
    "depth_bounded_brackets",
    "hex_shift",
    "instantiate",
    "nested_brackets",
    "pair_state",
    "parity",
]
