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


def load_cmudict_all(path) -> dict[str, list[str]]:
    """Every pronunciation CMUdict lists for a word, primary first.

    Unlike ``load_cmudict`` this strips the trailing ``# comment`` that some
    ``cmudict.dict`` lines carry (for example ``# place, danish``) and keeps
    the ``WORD(2)`` alternates. ``load_cmudict`` is left as it was, because
    the frozen v2 files were built with it.
    """
    lexicon: dict[str, list[str]] = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip() or line.startswith(";;;"):
                continue
            body = line.split("#", 1)[0].strip()
            word, _, pron = body.partition(" ")
            if not pron:
                continue
            key = word.split("(", 1)[0].lower()
            if not (key.isascii() and key.isalpha()):
                continue
            mapped = map_pronunciation(pron)
            bucket = lexicon.setdefault(key, [])
            if mapped and mapped not in bucket:
                bucket.append(mapped)
    return lexicon
