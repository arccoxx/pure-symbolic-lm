"""Cut reference text into clauses, and keep held-out phrases out of training text."""

from __future__ import annotations

import re

from pslm.order.table import tokenize

_DROP = re.compile(r"\[[^\]]*\]|\([^)]*\)|\"[^\"]*\"|--\s*[A-Z][A-Za-z.]*\.?")
_SPLIT = re.compile(r"[;.:!?]|\s\d+\.\s|--|Defn")
_PLAIN = re.compile(r"[A-Za-z' ,\-]+")


def clauses(text: str, min_words: int = 2, max_words: int = 40) -> list[list[str]]:
    """Token lists, one per clause. Bracketed notes, quotations and citations are dropped first."""
    out = []
    for piece in _SPLIT.split(_DROP.sub(" ", text)):
        piece = piece.strip()
        if not piece or not _PLAIN.fullmatch(piece):
            continue
        words = tokenize(piece)
        if min_words <= len(words) <= max_words:
            out.append(words)
    return out


def sub_ngrams(phrases, min_words: int = 3) -> set[tuple[str, ...]]:
    """Every contiguous run of at least ``min_words`` words inside any phrase, the phrase itself included."""
    found: set[tuple[str, ...]] = set()
    for words in phrases:
        words = tuple(words)
        for size in range(min_words, len(words) + 1):
            for start in range(len(words) - size + 1):
                found.add(words[start : start + size])
    return found


def contains_any(words, wanted: set[tuple[str, ...]], sizes) -> bool:
    """True when some contiguous run of ``words``, of a length in ``sizes``, is in ``wanted``."""
    words = tuple(words)
    for size in sizes:
        for start in range(len(words) - size + 1):
            if words[start : start + size] in wanted:
                return True
    return False
