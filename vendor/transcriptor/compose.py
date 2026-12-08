"""Composition of deterministic Mealy transducers.

``compose(outer, inner)`` is the single finite transducer for outer ∘ inner.
On every input string its output equals running ``inner`` and then ``outer``.
Regular transductions are closed under composition, so the result is another
total Mealy table, not a higher Chomsky tier.
"""

from __future__ import annotations

from .alphabet import require_name, utf8_key
from .table import MealyTransducer


def pair_state(left: str, right: str) -> str:
    """Injective encoding of a state pair. Names may contain any characters."""
    left_name = require_name(left, "state")
    right_name = require_name(right, "state")
    return f"{len(left_name)}:{left_name}{len(right_name)}:{right_name}"


def compose(outer: MealyTransducer, inner: MealyTransducer) -> MealyTransducer:
    """Return one transducer for ``outer`` applied to the output of ``inner``."""
    if not isinstance(outer, MealyTransducer) or not isinstance(inner, MealyTransducer):
        raise TypeError("compose expects two Mealy transducers")
    inner_out = {sym.name for sym in inner.output_alphabet.symbols}
    outer_in = {sym.name for sym in outer.input_alphabet.symbols}
    missing = sorted(inner_out - outer_in, key=utf8_key)
    if missing:
        listed = ", ".join(repr(name) for name in missing)
        raise ValueError(f"inner output symbols not in outer input alphabet: {listed}")
    transitions = []
    for left in inner.states:
        for right in outer.states:
            source = pair_state(left, right)
            for sym in inner.input_alphabet.sorted_symbols():
                next_left, emitted = inner.step(left, sym.name)
                right_state = right
                pieces: list[str] = []
                for symbol in emitted:
                    right_state, piece = outer.step(right_state, symbol)
                    pieces.extend(piece)
                transitions.append((source, sym.name, pair_state(next_left, right_state), tuple(pieces)))
    return MealyTransducer(
        input_alphabet=inner.input_alphabet,
        output_alphabet=outer.output_alphabet,
        start=pair_state(inner.start, outer.start),
        transitions=transitions,
    )
