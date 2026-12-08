"""Deterministic Mealy transducers and their canonical encoding.

A table is a total function from (state, input symbol) to (next state, output
string). Output strings are sequences of output-alphabet symbols and may be
empty. The same table always encodes to the same bytes.

Byte layout, big-endian (the canonical form, magic ``TTR1``):

- 4 bytes magic ``TTR1``
- u16 format version, currently 1
- u32 state count, then each state as u32 byte-length plus UTF-8, sorted by UTF-8
- u32 index of the start state in that list
- u32 input-symbol count, then each symbol the same way, sorted by UTF-8
- u32 output-symbol count, then each symbol the same way, sorted by UTF-8
- u32 transition count, which is ``|states| * |input|``
- for each pair in state-major, input-minor order: u32 state index, u32 input
  index, u32 next-state index, u32 output length, then that many output indices

``to_bits`` expands those bytes most-significant bit first.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence

from .alphabet import Alphabet, normalize_output, require_name, utf8_key

MAGIC = b"TTR1"
VERSION = 1


class MealyTransducer:
    """Total deterministic Mealy transducer. One row per state and input symbol."""

    def __init__(
        self,
        input_alphabet: Alphabet,
        output_alphabet: Alphabet,
        start: str,
        transitions: Sequence[tuple],
    ) -> None:
        if not isinstance(input_alphabet, Alphabet) or not isinstance(output_alphabet, Alphabet):
            raise TypeError("alphabets must be Alphabet instances")
        start_name = require_name(start, "start state")
        table: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}
        states = {start_name}
        for row in transitions:
            if not isinstance(row, tuple) or len(row) != 4:
                raise ValueError("transition must be (state, input, next, output)")
            state, symbol, nxt, output = row
            state_name = require_name(state, "state")
            next_name = require_name(nxt, "next state")
            if not isinstance(symbol, str) or symbol not in input_alphabet:
                raise ValueError(f"input symbol {symbol!r} is not in the input alphabet")
            produced = normalize_output(output, output_alphabet)
            key = (state_name, symbol)
            if key in table:
                raise ValueError(
                    f"deterministic table already has a transition for state {state_name!r} on {symbol!r}"
                )
            table[key] = (next_name, produced)
            states.add(state_name)
            states.add(next_name)
        ordered_states = tuple(sorted(states, key=utf8_key))
        for state_name in ordered_states:
            for sym in input_alphabet.sorted_symbols():
                if (state_name, sym.name) not in table:
                    raise ValueError(
                        f"missing transition for state {state_name!r} on {sym.name!r}; a Mealy table is total"
                    )
        self.input_alphabet = input_alphabet
        self.output_alphabet = output_alphabet
        self.start = start_name
        self._table = table
        self._states = ordered_states

    @property
    def states(self) -> tuple[str, ...]:
        return self._states

    def step(self, state: str, symbol: str) -> tuple[str, tuple[str, ...]]:
        try:
            return self._table[(state, symbol)]
        except KeyError:
            raise LookupError(f"no transition for state {state!r} on {symbol!r}") from None

    def transduce(self, symbols: Sequence[str]) -> tuple[str, ...]:
        if isinstance(symbols, str):
            raise TypeError("pass a sequence of symbol names, not a str")
        state = self.start
        output: list[str] = []
        for symbol in symbols:
            if not isinstance(symbol, str):
                raise TypeError("symbol name must be a str")
            if symbol not in self.input_alphabet:
                raise ValueError(f"symbol {symbol!r} is not in the input alphabet")
            state, piece = self._table[(state, symbol)]
            output.extend(piece)
        return tuple(output)

    def to_bytes(self) -> bytes:
        states = self._states
        inputs = tuple(sym.name for sym in self.input_alphabet.sorted_symbols())
        outputs = tuple(sym.name for sym in self.output_alphabet.sorted_symbols())
        state_index = {name: index for index, name in enumerate(states)}
        input_index = {name: index for index, name in enumerate(inputs)}
        output_index = {name: index for index, name in enumerate(outputs)}
        rows: list[tuple[int, int, int, tuple[int, ...]]] = []
        for state_name in states:
            for symbol in inputs:
                nxt, produced = self._table[(state_name, symbol)]
                rows.append(
                    (
                        state_index[state_name],
                        input_index[symbol],
                        state_index[nxt],
                        tuple(output_index[item] for item in produced),
                    )
                )
        parts = [MAGIC, struct.pack(">H", VERSION), struct.pack(">I", len(states))]
        for name in states:
            parts.append(_pack_str(name))
        parts.append(struct.pack(">I", state_index[self.start]))
        parts.append(struct.pack(">I", len(inputs)))
        for name in inputs:
            parts.append(_pack_str(name))
        parts.append(struct.pack(">I", len(outputs)))
        for name in outputs:
            parts.append(_pack_str(name))
        parts.append(struct.pack(">I", len(rows)))
        for state_i, input_i, next_i, produced in rows:
            parts.append(struct.pack(">I", state_i))
            parts.append(struct.pack(">I", input_i))
            parts.append(struct.pack(">I", next_i))
            parts.append(struct.pack(">I", len(produced)))
            for index in produced:
                parts.append(struct.pack(">I", index))
        return b"".join(parts)

    def to_bits(self) -> str:
        """MSB-first bit string of :meth:`to_bytes`."""
        return "".join(f"{byte:08b}" for byte in self.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> MealyTransducer:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("encoding must be bytes")
        cursor = _Cursor(bytes(data))
        magic = cursor.raw(4)
        if magic != MAGIC:
            raise ValueError("not a TTR1 transcriptor encoding")
        version = cursor.u16()
        if version != VERSION:
            raise ValueError(f"unsupported transcriptor version {version}")
        states = _read_sorted_names(cursor, "state")
        if not states:
            raise ValueError("a transducer needs a start state")
        start_index = cursor.u32()
        if start_index >= len(states):
            raise ValueError("start index out of range")
        inputs = _read_sorted_names(cursor, "input symbol")
        outputs = _read_sorted_names(cursor, "output symbol")
        n_trans = cursor.u32()
        expected = len(states) * len(inputs)
        if n_trans != expected:
            raise ValueError("transition count is not |states| * |input alphabet|")
        if n_trans > len(cursor.data) - cursor.i:
            raise ValueError("truncated transcriptor encoding")
        transitions: list[tuple] = []
        for state_i in range(len(states)):
            for input_i in range(len(inputs)):
                got_state = cursor.u32()
                got_input = cursor.u32()
                next_i = cursor.u32()
                n_out = cursor.u32()
                if (got_state, got_input) != (state_i, input_i):
                    raise ValueError("transitions are not in canonical order")
                if next_i >= len(states):
                    raise ValueError("next-state index out of range")
                if n_out > len(cursor.data) - cursor.i:
                    raise ValueError("truncated transcriptor encoding")
                produced = []
                for _ in range(n_out):
                    out_i = cursor.u32()
                    if out_i >= len(outputs):
                        raise ValueError("output index out of range")
                    produced.append(outputs[out_i])
                transitions.append((states[state_i], inputs[input_i], states[next_i], tuple(produced)))
        cursor.finish()
        return cls(
            input_alphabet=Alphabet(inputs),
            output_alphabet=Alphabet(outputs),
            start=states[start_index],
            transitions=transitions,
        )

    @classmethod
    def from_bits(cls, bits: str) -> MealyTransducer:
        if not isinstance(bits, str) or any(ch not in "01" for ch in bits) or len(bits) % 8 != 0:
            raise ValueError("bit string must be 0/1 and a multiple of 8")
        data = bytes(int(bits[index : index + 8], 2) for index in range(0, len(bits), 8))
        return cls.from_bytes(data)


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack(">I", len(raw)) + raw


def _read_sorted_names(cursor: _Cursor, what: str) -> tuple[str, ...]:
    count = cursor.u32()
    if count > len(cursor.data) - cursor.i:
        raise ValueError("count exceeds remaining bytes")
    names = tuple(cursor.string() for _ in range(count))
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate {what}")
    if names != tuple(sorted(names, key=utf8_key)):
        raise ValueError(f"{what}s are not in canonical order")
    return names


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.i = 0

    def raw(self, n: int) -> bytes:
        if n > len(self.data) - self.i:
            raise ValueError("truncated transcriptor encoding")
        chunk = self.data[self.i : self.i + n]
        self.i += n
        return chunk

    def u16(self) -> int:
        return struct.unpack(">H", self.raw(2))[0]

    def u32(self) -> int:
        return struct.unpack(">I", self.raw(4))[0]

    def string(self) -> str:
        n = self.u32()
        if n > len(self.data) - self.i:
            raise ValueError("truncated transcriptor encoding")
        raw = self.raw(n)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("name is not utf-8") from exc
        if text == "":
            raise ValueError("empty name in encoding")
        return text

    def finish(self) -> None:
        if self.i != len(self.data):
            raise ValueError("trailing bytes in transcriptor encoding")
