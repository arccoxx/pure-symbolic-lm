"""Map CMUdict ARPABET onto the NRL phoneme symbols used by the core.

CMUdict is the independent pronunciation source. The core is not consulted
when this mapping runs.

Documented rules, applied to each whitespace-separated CMU token:

1. A trailing stress digit 0, 1, or 2 is removed. AE1 -> AE.
2. AH0 (unstressed) becomes AX, the NRL schwa. AH1 and AH2 stay AH.
3. NG becomes NX. NRL writes the velar nasal as NX.
4. Every other base symbol is kept (AA, AO, CH, DH, EH, ER, EY, ...).

Alternate pronunciations (WORD(2) lines) are ignored. The first line for a
word is the primary gold.
"""

from __future__ import annotations


def map_token(token: str) -> str:
    raw = token.strip().upper()
    stress = ""
    if raw and raw[-1] in {"0", "1", "2"}:
        stress = raw[-1]
        raw = raw[:-1]
    if raw == "AH" and stress == "0":
        return "AX"
    if raw == "NG":
        return "NX"
    return raw


def map_pronunciation(pronunciation: str) -> str:
    return " ".join(map_token(part) for part in pronunciation.split() if part)


def load_cmudict(path) -> dict[str, str]:
    lexicon = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line or line.startswith(";;;"):
                continue
            word, _, pron = line.strip().partition(" ")
            if not pron or word.endswith(")"):
                continue
            key = word.lower()
            if key.isalpha() and key not in lexicon:
                lexicon[key] = map_pronunciation(pron)
    return lexicon
