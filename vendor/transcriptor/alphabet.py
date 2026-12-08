"""Finite alphabets and interned symbols.

An alphabet may have any finite size, including zero and one. There is no
maximum. Two constructions of the same name return the same Symbol object.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Sequence


class Symbol:
    """A single interned symbol name."""

    __slots__ = ("name",)
    _table: dict[str, Symbol] = {}

    def __new__(cls, name: str) -> Symbol:
        if not isinstance(name, str):
            raise TypeError("symbol name must be a str")
        if name == "":
            raise ValueError("symbol name must be non-empty")
        found = cls._table.get(name)
        if found is not None:
            return found
        obj = object.__new__(cls)
        obj.name = sys.intern(name)
        cls._table[name] = obj
        return obj

    def __repr__(self) -> str:
        return f"Symbol({self.name!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Symbol):
            return self.name == other.name
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.name)


class Alphabet:
    """A finite ordered set of symbols. Declaration order is preserved."""

    def __init__(self, symbols: Iterable[str | Symbol], *, name: str = "") -> None:
        ordered: list[Symbol] = []
        seen: set[str] = set()
        for item in symbols:
            sym = item if isinstance(item, Symbol) else Symbol(item)
            if sym.name in seen:
                raise ValueError(f"duplicate symbol {sym.name!r}")
            seen.add(sym.name)
            ordered.append(sym)
        self.name = name
        self.symbols = tuple(ordered)
        self._by_name = {sym.name: sym for sym in ordered}

    def __len__(self) -> int:
        return len(self.symbols)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, Symbol):
            return item.name in self._by_name
        if isinstance(item, str):
            return item in self._by_name
        return False

    def __iter__(self):
        return iter(self.symbols)

    def sorted_symbols(self) -> tuple[Symbol, ...]:
        """Symbols in UTF-8 byte order. Encoding uses this order."""
        return tuple(sorted(self.symbols, key=lambda sym: sym.name.encode("utf-8")))


def require_name(value: object, what: str) -> str:
    if not isinstance(value, str) or value == "":
        raise ValueError(f"{what} must be a non-empty string")
    return sys.intern(value)


def normalize_output(output: object, alphabet: Alphabet) -> tuple[str, ...]:
    """One symbol name is one symbol. A str is not split into characters.

    "" and () are the empty output string. A non-empty str must itself be a
    member of the output alphabet. A list or tuple is a sequence of members.
    """

    if isinstance(output, str):
        if output == "":
            return ()
        if output not in alphabet:
            raise ValueError(f"output symbol {output!r} is not in the output alphabet")
        return (output,)
    if isinstance(output, (list, tuple)):
        names: list[str] = []
        for item in output:
            if isinstance(item, Symbol):
                name = item.name
            elif isinstance(item, str):
                if item == "":
                    raise ValueError("output symbol must be non-empty")
                name = item
            else:
                raise TypeError("output symbol must be a str")
            if name not in alphabet:
                raise ValueError(f"output symbol {name!r} is not in the output alphabet")
            names.append(name)
        return tuple(names)
    raise TypeError("output must be a symbol name or a sequence of symbol names")


def utf8_key(name: str) -> bytes:
    return name.encode("utf-8")


def coerce_input(symbols: object, alphabet: Alphabet) -> tuple[str, ...]:
    """Turn a caller value into a tuple of symbol names.

    A str is a sequence of characters when every alphabet symbol is one
    character long. That is the Caesar and hex case. A str is rejected when
    any symbol is longer than one character, because splitting it would guess
    a segmentation. A list or tuple is always a sequence of whole names.
    """

    if isinstance(symbols, str):
        if any(len(sym.name) != 1 for sym in alphabet.symbols):
            raise TypeError("pass a sequence of symbol names, not a str")
        return tuple(symbols)
    if isinstance(symbols, (bytes, bytearray)) or not isinstance(symbols, Sequence):
        raise TypeError("pass a sequence of symbol names")
    names: list[str] = []
    for symbol in symbols:
        if not isinstance(symbol, str):
            raise TypeError("symbol name must be a str")
        names.append(symbol)
    return tuple(names)
