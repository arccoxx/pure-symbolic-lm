"""Finite symbol table. Formulas are compositions of these ids."""

from __future__ import annotations

import json
from pathlib import Path


def table_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "symbols.json"


def load_symbols(path: Path | None = None) -> dict:
    rows = json.loads((path or table_path()).read_text(encoding="utf-8"))
    indexes = {"id": {}, "unicode": {}, "ascii": {}, "latex": {}}
    for row in rows:
        for key in indexes:
            if row[key] in indexes[key]:
                raise ValueError(f"duplicate {key}: {row[key]!r}")
            indexes[key][row[key]] = row
    return {"rows": rows, "by": indexes}


def round_trip(indexes: dict, row: dict) -> int:
    by_unicode = indexes["unicode"][row["unicode"]]["id"]
    by_ascii = indexes["ascii"][row["ascii"]]["id"]
    by_latex = indexes["latex"][row["latex"]]["id"]
    if not by_unicode == by_ascii == by_latex == row["id"]:
        raise ValueError(row["id"])
    return row["id"]
