"""One stack, and the context-free pushdown interface built on it.

The regular tier has no memory beyond its finite state. This module is the
context-free extension: a finite control plus a single stack. Rules are
real-time (one input symbol each, no epsilon moves) and deterministic.
Context-sensitive and recursively enumerable devices are not implemented here.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from .alphabet import Alphabet, normalize_output, require_name


class Stack:
    """A classic push/pop stack of non-empty symbol names."""

    def __init__(self) -> None:
        self._items: list[str] = []

    def push(self, symbol: str) -> None:
        if not isinstance(symbol, str) or symbol == "":
            raise ValueError("stack symbol must be a non-empty string")
        self._items.append(sys.intern(symbol))

    def pop(self) -> str:
        if not self._items:
            raise IndexError("pop from empty stack")
        return self._items.pop()

    def peek(self) -> str | None:
        if not self._items:
            return None
        return self._items[-1]

    def __len__(self) -> int:
        return len(self._items)


class PushdownTransducer:
    """Context-free tier: a deterministic real-time pushdown transducer.

    Finite control plus one stack. A rule is
    ``(state, input, stack top or None, next state, stack op, output)``.
    ``None`` matches only the empty stack. The stack op is ``("push", symbol)``,
    ``("pop",)``, or ``("noop",)``. This is an interface with a minimal working
    stack machine, not a grammar compiler.
    """

    def __init__(
        self,
        input_alphabet: Alphabet,
        output_alphabet: Alphabet,
        stack_alphabet: Alphabet,
        start: str,
        transitions: Sequence[tuple],
    ) -> None:
        if not all(isinstance(alphabet, Alphabet) for alphabet in (input_alphabet, output_alphabet, stack_alphabet)):
            raise TypeError("alphabets must be Alphabet instances")
        start_name = require_name(start, "start state")
        table: dict[tuple[str, str, str | None], tuple] = {}
        for row in transitions:
            if not isinstance(row, tuple) or len(row) != 6:
                raise ValueError("pushdown transition must have 6 fields")
            state, symbol, top, nxt, op, output = row
            state_name = require_name(state, "state")
            next_name = require_name(nxt, "next state")
            if not isinstance(symbol, str) or symbol not in input_alphabet:
                raise ValueError(f"input symbol {symbol!r} is not in the input alphabet")
            top_name = _parse_top(top, stack_alphabet)
            parsed = _parse_op(op, stack_alphabet)
            if parsed[0] == "pop" and top_name is None:
                raise ValueError("pop requires a stack top")
            produced = normalize_output(output, output_alphabet)
            key = (state_name, symbol, top_name)
            if key in table:
                raise ValueError(
                    f"deterministic pushdown table already has a transition for {state_name!r} on {symbol!r} with top {top_name!r}"
                )
            table[key] = (next_name, parsed, produced)
        self.input_alphabet = input_alphabet
        self.output_alphabet = output_alphabet
        self.stack_alphabet = stack_alphabet
        self.start = start_name
        self._table = table

    def transduce(self, symbols: Sequence[str]) -> tuple[str, ...]:
        if isinstance(symbols, str):
            raise TypeError("pass a sequence of symbol names, not a str")
        stack = Stack()
        state = self.start
        output: list[str] = []
        for symbol in symbols:
            if not isinstance(symbol, str):
                raise TypeError("symbol name must be a str")
            if symbol not in self.input_alphabet:
                raise ValueError(f"symbol {symbol!r} is not in the input alphabet")
            top = stack.peek()
            try:
                nxt, op, produced = self._table[(state, symbol, top)]
            except KeyError:
                raise LookupError(
                    f"no pushdown transition for state {state!r} on {symbol!r} with top {top!r}"
                ) from None
            if op[0] == "push":
                stack.push(op[1])
            elif op[0] == "pop":
                stack.pop()
            state = nxt
            output.extend(produced)
        return tuple(output)


def _parse_top(top: object, stack_alphabet: Alphabet) -> str | None:
    if top is None:
        return None
    if isinstance(top, str) and top in stack_alphabet:
        return top
    raise ValueError(f"stack top {top!r} is not in the stack alphabet")


def _parse_op(op: object, stack_alphabet: Alphabet) -> tuple:
    if not isinstance(op, tuple) or not op or not isinstance(op[0], str):
        raise ValueError(f"bad stack op {op!r}")
    if op[0] == "noop" and len(op) == 1:
        return ("noop",)
    if op[0] == "pop" and len(op) == 1:
        return ("pop",)
    if op[0] == "push" and len(op) == 2 and isinstance(op[1], str) and op[1] in stack_alphabet:
        return ("push", op[1])
    raise ValueError(f"bad stack op {op!r}")
