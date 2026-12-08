"""Acceptance examples from the transcriptor architecture.

The Caesar and hex maps are the regular core. The bounded polynomial
enumerates the same Caesar pairs inside a declared range. It is not the
Diophantine tier. The bracket maps show a fixed depth staying regular and
unbounded nesting using the one stack.
"""

from __future__ import annotations

from .alphabet import Alphabet
from .stack import PushdownTransducer
from .table import MealyTransducer

_LETTERS = tuple(chr(ord("A") + i) for i in range(26))
_HEX = tuple("0123456789ABCDEF")
_CAESAR_K = (-1, 0, 1)


def _signed_name(kind: str, shift: int, modulus: int) -> str:
    signed = shift if shift <= modulus // 2 else shift - modulus
    if signed < 0:
        return f"{kind}-minus-{-signed}"
    return f"{kind}-plus-{signed}"


def caesar(shift: int, *, name: str | None = None, version: int = 1) -> MealyTransducer:
    """One-state Caesar map on A–Z. ``shift`` is the forward offset mod 26."""
    if isinstance(shift, bool) or not isinstance(shift, int):
        raise TypeError("shift must be an int")
    offset = shift % 26
    alphabet = Alphabet(_LETTERS)
    rows = [("q0", _LETTERS[i], "q0", _LETTERS[(i + offset) % 26]) for i in range(26)]
    return MealyTransducer(
        input_alphabet=alphabet,
        output_alphabet=alphabet,
        start="q0",
        transitions=rows,
        name=_signed_name("caesar", offset, 26) if name is None else name,
        version=version,
        accepting=("q0",),
    )


def hex_shift(shift: int = 1, *, name: str | None = None, version: int = 1) -> MealyTransducer:
    """One-state shift on the 16 hex digits."""
    if isinstance(shift, bool) or not isinstance(shift, int):
        raise TypeError("shift must be an int")
    offset = shift % 16
    alphabet = Alphabet(_HEX)
    rows = [("q0", _HEX[i], "q0", _HEX[(i + offset) % 16]) for i in range(16)]
    return MealyTransducer(
        input_alphabet=alphabet,
        output_alphabet=alphabet,
        start="q0",
        transitions=rows,
        name=_signed_name("hex", offset, 16) if name is None else name,
        version=version,
        accepting=("q0",),
    )


def bounded_caesar_pairs(shift: int) -> tuple[tuple[int, int], ...]:
    """Solutions of ``y - x - shift - 26k = 0`` inside a fixed bound.

    ``x`` and ``y`` stay in ``0..25``. ``k`` stays in ``{-1, 0, 1}``. Shifts
    outside ``-25..25`` are rejected rather than searched. This is the bounded
    special case that matches a Caesar table. It does not run the Diophantine
    tier.
    """

    if isinstance(shift, bool) or not isinstance(shift, int):
        raise TypeError("shift must be an int")
    if shift < -25 or shift > 25:
        raise ValueError("shift is outside the declared bound -25..25")
    found: list[tuple[int, int]] = []
    for x in range(26):
        for k in _CAESAR_K:
            y = x + shift + 26 * k
            if 0 <= y <= 25:
                found.append((x, y))
    return tuple(found)


def depth_bounded_brackets(max_depth: int = 1) -> MealyTransducer:
    """Regular bracket counter that stops at ``max_depth``.

    One more open parenthesis has no row. The run abstains. It does not guess
    a match.
    """

    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise ValueError("max_depth must be a positive int")
    states = [f"d{depth}" for depth in range(max_depth + 1)]
    rows = []
    for depth, state in enumerate(states):
        if depth < max_depth:
            rows.append((state, "(", states[depth + 1], ""))
        if depth > 0:
            rows.append((state, ")", states[depth - 1], "x"))
    return MealyTransducer(
        input_alphabet=Alphabet(["(", ")"]),
        output_alphabet=Alphabet(["x"]),
        start="d0",
        transitions=rows,
        name=f"brackets-depth-{max_depth}",
        states=states,
    )


def parity() -> MealyTransducer:
    """Running parity on bits. ``110`` emits ``100``, as in the core-circuit note."""
    bits = Alphabet(["0", "1"])
    rows = [
        ("E", "0", "E", "0"),
        ("E", "1", "O", "1"),
        ("O", "0", "O", "1"),
        ("O", "1", "E", "0"),
    ]
    return MealyTransducer(
        input_alphabet=bits,
        output_alphabet=bits,
        start="E",
        transitions=rows,
        name="parity",
        accepting=("E", "O"),
    )


def all_bits() -> MealyTransducer:
    """Fold of AND. The answer is the state after the stream. Empty stays ``1``."""
    bits = Alphabet(["0", "1"])
    rows = [
        ("1", "0", "0", "0"),
        ("1", "1", "1", "1"),
        ("0", "0", "0", "0"),
        ("0", "1", "0", "0"),
    ]
    return MealyTransducer(
        input_alphabet=bits,
        output_alphabet=bits,
        start="1",
        transitions=rows,
        name="all-bits",
    )


def nested_brackets() -> PushdownTransducer:
    """One stack for parentheses nested to any depth. Each match emits ``x``."""
    return PushdownTransducer(
        input_alphabet=Alphabet(["(", ")"]),
        output_alphabet=Alphabet(["x"]),
        stack_alphabet=Alphabet(["X"]),
        start="q0",
        transitions=[
            ("q0", "(", None, "q0", ("push", "X"), ""),
            ("q0", "(", "X", "q0", ("push", "X"), ""),
            ("q0", ")", "X", "q0", ("pop",), "x"),
        ],
        name="brackets-stack",
    )
