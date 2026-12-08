"""Deterministic Mealy transducers and their canonical encoding.

A row is state × input symbol → next state × output string. The output string
may be empty, so a fixed-size buffer can fill. The machine is unweighted.

A run that sees a symbol outside the alphabet, a missing row, or two rows that
disagree abstains. The output is the string ``unknown``. The trace names the
cause: ``symbol-outside-alphabet``, ``no-transition``, or ``conflict``. The
circuit does not substitute a nearby symbol.

Byte layout, big-endian (canonical form, magic ``TTR1``):

- 4 bytes magic ``TTR1``
- u16 format version, currently 1
- u32 map version
- map name as u32 byte-length plus UTF-8 (the name may be empty)
- u32 state count, then each state the same way, sorted by UTF-8
- u32 index of the start state
- u32 input-symbol count, then each symbol, sorted by UTF-8
- u32 output-symbol count, then each symbol, sorted by UTF-8
- u32 accepting-state count, then those state indices in order. Zero means
  the map does not restrict the final state
- u32 transition count, then each defined row in state-major, input-minor
  order: u32 state, u32 input, u32 next, u32 output length, output indices

Missing rows are omitted. They are not filled in. ``to_bits`` expands the
bytes most-significant bit first. A table with a conflict has no canonical
bytes, because writing one would choose a row.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence

from .alphabet import Alphabet, coerce_input, normalize_output, require_name, utf8_key

MAGIC = b"TTR1"
VERSION = 1
_UNKNOWN = "unknown"


class Run:
    """One transduction: an output, a status, and the steps that fired."""

    __slots__ = ("output", "status", "trace", "final_state")

    def __init__(self, output: tuple[str, ...] | str, trace: Sequence[dict], final_state: str) -> None:
        self.output = output
        self.status = "unknown" if output == _UNKNOWN else "ok"
        self.trace = tuple(trace)
        self.final_state = final_state


class MealyTransducer:
    """Deterministic Mealy transducer. Output is written on the transition."""

    def __init__(
        self,
        input_alphabet: Alphabet,
        output_alphabet: Alphabet,
        start: str,
        transitions: Sequence[tuple],
        *,
        name: str = "",
        version: int = 1,
        states: Sequence[str] | None = None,
        accepting: Sequence[str] | None = None,
    ) -> None:
        if not isinstance(input_alphabet, Alphabet) or not isinstance(output_alphabet, Alphabet):
            raise TypeError("alphabets must be Alphabet instances")
        if not isinstance(name, str):
            raise TypeError("map name must be a str")
        if isinstance(version, bool) or not isinstance(version, int) or not 0 <= version <= 0xFFFFFFFF:
            raise ValueError("map version must be an integer in 0..2**32-1")
        start_name = require_name(start, "start state")
        table: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}
        conflicts: set[tuple[str, str]] = set()
        found_states = {start_name}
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
            found_states.add(state_name)
            found_states.add(next_name)
            if key in conflicts:
                continue
            if key in table and table[key] != (next_name, produced):
                del table[key]
                conflicts.add(key)
                continue
            table[key] = (next_name, produced)
        if states is not None:
            for extra in states:
                found_states.add(require_name(extra, "state"))
        ordered = tuple(sorted(found_states, key=utf8_key))
        if accepting:
            accept = frozenset(require_name(item, "accepting state") for item in accepting)
            missing = accept - set(ordered)
            if missing:
                raise ValueError(f"accepting state {sorted(missing)[0]!r} is not in the map")
        else:
            accept = frozenset()
        ids: dict[tuple[str, str], str] = {}
        for number, key in enumerate(sorted(table, key=lambda item: (utf8_key(item[0]), utf8_key(item[1])))):
            ids[key] = f"t{number}"
        self.input_alphabet = input_alphabet
        self.output_alphabet = output_alphabet
        self.start = start_name
        self.name = name
        self.version = version
        self.accepting = accept
        self._table = table
        self._conflicts = conflicts
        self._states = ordered
        self._ids = ids
        self.level = "regular"

    @property
    def states(self) -> tuple[str, ...]:
        return self._states

    @property
    def map_label(self) -> str:
        return f"{self.name}@{self.version}"

    def _cell(self, state: str, symbol: str):
        key = (state, symbol)
        if key in self._conflicts:
            return "conflict"
        return self._table.get(key)

    def run(self, symbols: Sequence[str] | str) -> Run:
        symbols = coerce_input(symbols, self.input_alphabet)
        state = self.start
        emitted: list[str] = []
        trace: list[dict] = []
        for offset, symbol in enumerate(symbols):
            if symbol not in self.input_alphabet:
                trace.append(self._step(state, symbol, _UNKNOWN, "symbol-outside-alphabet", state, offset))
                return Run(_UNKNOWN, trace, state)
            cell = self._cell(state, symbol)
            if cell == "conflict":
                trace.append(self._step(state, symbol, _UNKNOWN, "conflict", state, offset))
                return Run(_UNKNOWN, trace, state)
            if cell is None:
                trace.append(self._step(state, symbol, _UNKNOWN, "no-transition", state, offset))
                return Run(_UNKNOWN, trace, state)
            nxt, produced = cell
            trace.append(self._step(state, symbol, produced, self._ids[(state, symbol)], nxt, offset))
            emitted.extend(produced)
            state = nxt
        return Run(tuple(emitted), trace, state)

    def transduce(self, symbols: Sequence[str] | str) -> tuple[str, ...] | str:
        return self.run(symbols).output

    def _step(self, state: str, symbol: str, output: tuple[str, ...] | str, rule_id: str, nxt: str, offset: int) -> dict:
        return {
            "id": rule_id,
            "input": symbol,
            "map": self.map_label,
            "next": nxt,
            "offset": offset,
            "output": output,
            "state": state,
        }

    def inverse(self) -> MealyTransducer:
        """Letter-to-letter inverse. Refuse when the map is not a bijection.

        An erasing map, a partial map, and a map that sends two inputs to the
        same output do not get an invented inverse.
        """

        if self._conflicts:
            raise ValueError("no inverse is defined for this map")
        rows: list[tuple] = []
        for state in self._states:
            seen_out: dict[str, str] = {}
            for sym in self.input_alphabet.sorted_symbols():
                cell = self._table.get((state, sym.name))
                if cell is None or len(cell[1]) != 1:
                    raise ValueError("no inverse is defined for this map")
                nxt, produced = cell
                out = produced[0]
                if out in seen_out:
                    raise ValueError("no inverse is defined for this map")
                seen_out[out] = sym.name
                rows.append((state, out, nxt, sym.name))
            if set(seen_out) != {sym.name for sym in self.output_alphabet.symbols}:
                raise ValueError("no inverse is defined for this map")
        return MealyTransducer(
            input_alphabet=self.output_alphabet,
            output_alphabet=self.input_alphabet,
            start=self.start,
            transitions=rows,
            name=f"inverse({self.name})",
            version=self.version,
            states=self._states,
            accepting=tuple(sorted(self.accepting, key=utf8_key)),
        )

    def to_bytes(self) -> bytes:
        if self._conflicts:
            raise ValueError("table has a conflict and has no canonical encoding")
        states = self._states
        inputs = tuple(sym.name for sym in self.input_alphabet.sorted_symbols())
        outputs = tuple(sym.name for sym in self.output_alphabet.sorted_symbols())
        state_index = {name: index for index, name in enumerate(states)}
        input_index = {name: index for index, name in enumerate(inputs)}
        output_index = {name: index for index, name in enumerate(outputs)}
        rows: list[tuple[int, int, int, tuple[int, ...]]] = []
        for state_name, symbol in sorted(self._table, key=lambda item: (utf8_key(item[0]), utf8_key(item[1]))):
            nxt, produced = self._table[(state_name, symbol)]
            rows.append(
                (
                    state_index[state_name],
                    input_index[symbol],
                    state_index[nxt],
                    tuple(output_index[item] for item in produced),
                )
            )
        parts = [MAGIC, struct.pack(">H", VERSION), struct.pack(">I", self.version), _pack_str(self.name)]
        parts.append(struct.pack(">I", len(states)))
        for name in states:
            parts.append(_pack_str(name))
        parts.append(struct.pack(">I", state_index[self.start]))
        parts.append(struct.pack(">I", len(inputs)))
        for name in inputs:
            parts.append(_pack_str(name))
        parts.append(struct.pack(">I", len(outputs)))
        for name in outputs:
            parts.append(_pack_str(name))
        accept_indices = sorted(state_index[name] for name in self.accepting)
        parts.append(struct.pack(">I", len(accept_indices)))
        for index in accept_indices:
            parts.append(struct.pack(">I", index))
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
        if cursor.raw(4) != MAGIC:
            raise ValueError("not a TTR1 transcriptor encoding")
        format_version = cursor.u16()
        if format_version != VERSION:
            raise ValueError(f"unsupported transcriptor version {format_version}")
        map_version = cursor.u32()
        name = cursor.string(allow_empty=True)
        states = _read_sorted_names(cursor, "state")
        if not states:
            raise ValueError("a transducer needs a start state")
        start_index = cursor.u32()
        if start_index >= len(states):
            raise ValueError("start index out of range")
        inputs = _read_sorted_names(cursor, "input symbol")
        outputs = _read_sorted_names(cursor, "output symbol")
        n_accept = cursor.u32()
        if n_accept > len(states) or n_accept > len(cursor.data) - cursor.i:
            raise ValueError("truncated transcriptor encoding")
        accept: list[str] = []
        previous = -1
        for _ in range(n_accept):
            index = cursor.u32()
            if index >= len(states) or index <= previous:
                raise ValueError("accepting states are not in canonical order")
            previous = index
            accept.append(states[index])
        n_trans = cursor.u32()
        if n_trans > len(cursor.data) - cursor.i:
            raise ValueError("truncated transcriptor encoding")
        transitions: list[tuple] = []
        previous_pair = (-1, -1)
        for _ in range(n_trans):
            state_i = cursor.u32()
            input_i = cursor.u32()
            next_i = cursor.u32()
            n_out = cursor.u32()
            if state_i >= len(states) or input_i >= len(inputs) or next_i >= len(states):
                raise ValueError("transition index out of range")
            if (state_i, input_i) <= previous_pair:
                raise ValueError("transitions are not in canonical order")
            previous_pair = (state_i, input_i)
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
            name=name,
            version=map_version,
            states=states,
            accepting=tuple(accept),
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

    def string(self, allow_empty: bool = False) -> str:
        n = self.u32()
        if n > len(self.data) - self.i:
            raise ValueError("truncated transcriptor encoding")
        raw = self.raw(n)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("name is not utf-8") from exc
        if text == "" and not allow_empty:
            raise ValueError("empty name in encoding")
        return text

    def finish(self) -> None:
        if self.i != len(self.data):
            raise ValueError("trailing bytes in transcriptor encoding")
