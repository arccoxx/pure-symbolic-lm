#!/usr/bin/env python3
"""Write data/symbols.json. ASCII ids are the codepoints. Logic ids start at 128."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONTROLS = [
    "NUL", "SOH", "STX", "ETX", "EOT", "ENQ", "ACK", "BEL",
    "BS", "HT", "LF", "VT", "FF", "CR", "SO", "SI",
    "DLE", "DC1", "DC2", "DC3", "DC4", "NAK", "SYN", "ETB",
    "CAN", "EM", "SUB", "ESC", "FS", "GS", "RS", "US",
]

LATEX_SPECIAL = {
    "\\": r"\textbackslash",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "^": r"\textasciicircum",
    "~": r"\textasciitilde",
}

# (codepoint, ascii fallback, latex). Names come from unicodedata.
LOGIC = [
    (0x2200, "forall", r"\forall"),
    (0x2203, "exists", r"\exists"),
    (0x2227, "and", r"\land"),
    (0x2228, "or", r"\lor"),
    (0x00AC, "not", r"\neg"),
    (0x2192, "->", r"\to"),
    (0x2190, "<-", r"\leftarrow"),
    (0x2194, "<->", r"\leftrightarrow"),
    (0x21D2, "=>", r"\Rightarrow"),
    (0x22A2, "|-", r"\vdash"),
    (0x22A8, "|=", r"\models"),
    (0x2208, "in", r"\in"),
    (0x2209, "notin", r"\notin"),
    (0x2261, "equiv", r"\equiv"),
    (0x2260, "neq", r"\neq"),
    (0x25A1, "always", r"\Box"),
    (0x25C7, "eventually", r"\Diamond"),
    (0x25CB, "next", r"\bigcirc"),
    # No Mathematical Operators codepoint is assigned to UNTIL. U+1D4B0 is the
    # single-character spelling; the ASCII fallback is the keyword `until`.
    (0x1D4B0, "until", r"\until"),
]


def _ascii_row(code: int) -> dict:
    char = chr(code)
    if code < 32:
        spelling = CONTROLS[code]
        name = f"CONTROL {spelling}"
        latex = rf"\texttt{{{spelling}}}"
    elif code == 32:
        spelling = "SP"
        name = "SPACE"
        latex = r"\ "
    elif code == 127:
        spelling = "DEL"
        name = "DELETE"
        latex = r"\texttt{DEL}"
    else:
        spelling = char
        name = unicodedata.name(char)
        latex = LATEX_SPECIAL.get(char, char)
    return {
        "ascii": spelling,
        "id": code,
        "latex": latex,
        "layer": "ascii",
        "name": name,
        "unicode": char,
    }


def _logic_row(index: int, code: int, spelling: str, latex: str) -> dict:
    char = chr(code)
    return {
        "ascii": spelling,
        "id": 128 + index,
        "latex": latex,
        "layer": "logic",
        "name": unicodedata.name(char),
        "unicode": char,
    }


def rows() -> list[dict]:
    built = [_ascii_row(code) for code in range(128)]
    built.extend(_logic_row(index, *item) for index, item in enumerate(LOGIC))
    return built


def main() -> None:
    payload = rows()
    path = ROOT / "data" / "symbols.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(payload)} symbols to {path}")


if __name__ == "__main__":
    main()
