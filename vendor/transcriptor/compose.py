"""Composition of deterministic Mealy transducers.

``compose(outer, inner)`` is the single finite transducer for outer ∘ inner.
On every input string its output equals running ``inner`` and then ``outer``.
Regular transductions are closed under composition, so the result is another
finite Mealy table, not a higher Chomsky tier.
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
    """Return one transducer for ``outer`` applied to the output of ``inner``.

    Rows that the factors do not define are omitted. The composite stays a
    finite Mealy table. A factor that is not a function is refused, because
    building a row would choose one of the disagreeing outputs.
    """
    if not isinstance(outer, MealyTransducer) or not isinstance(inner, MealyTransducer):
        raise TypeError("compose expects two Mealy transducers")
    if inner._conflicts or outer._conflicts:
        raise ValueError("cannot compose a table that has a conflict")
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
                cell = inner._cell(left, sym.name)
                if cell is None:
                    continue
                next_left, emitted = cell
                right_state = right
                pieces: list[str] = []
                blocked = False
                for symbol in emitted:
                    step = outer._cell(right_state, symbol)
                    if step is None:
                        blocked = True
                        break
                    right_state, piece = step
                    pieces.extend(piece)
                if blocked:
                    continue
                transitions.append((source, sym.name, pair_state(next_left, right_state), tuple(pieces)))
    return MealyTransducer(
        input_alphabet=inner.input_alphabet,
        output_alphabet=outer.output_alphabet,
        start=pair_state(inner.start, outer.start),
        transitions=transitions,
        name=f"({outer.name})o({inner.name})",
        version=1,
    )


def compose_pushdown(*_args, **_kwargs):
    """Refuse a pushdown composite.

    Pushdown transductions are not closed under composition in general.
    Inventing the composite would leave the tier without saying so. The
    regular core is the tier that composes.
    """

    raise NotImplementedError(
        "pushdown transductions are not closed under composition; "
        "refusing to invent a composite. The regular core is the tier that composes."
    )
