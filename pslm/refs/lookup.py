"""Read every available reference source through one object.

    refs = References()
    refs.definitions("bank")        -> {"webster1913": [...], "oewn2024": [...]}
    refs.synonyms("big")            -> {"large": 2, "huge": 1, ...}   value = sources that agree
    refs.phrases("idioms")          -> [("magpie", "bear fruit"), ...]

A source whose file is missing is skipped and listed in ``refs.missing``.
"""

from __future__ import annotations

import json
from pathlib import Path

from pslm.refs.registry import KINDS, PHRASE_KINDS, Source, load_registry, normalised_path


def _rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


class References:
    def __init__(self, root: Path | None = None, registry: list[Source] | None = None, only=None):
        self.root = root
        self.sources = registry if registry is not None else load_registry()
        if only is not None:
            keep = set(only)
            self.sources = [s for s in self.sources if s.name in keep]
        self.missing: list[tuple[str, str]] = []
        self._defs: dict[str, dict[str, list[str]]] | None = None
        self._syn: dict[str, dict[str, list[str]]] | None = None

    def available(self, kind: str) -> list[Source]:
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind}")
        found = []
        for source in self.sources:
            if kind not in source.kinds:
                continue
            if normalised_path(source, kind, self.root).is_file():
                found.append(source)
            elif (source.name, kind) not in self.missing:
                self.missing.append((source.name, kind))
        return found

    def rows(self, source: Source, kind: str):
        return _rows(normalised_path(source, kind, self.root))

    def _load_defs(self):
        if self._defs is None:
            self._defs = {}
            for source in self.available("dictionary"):
                table = {}
                for row in self.rows(source, "dictionary"):
                    table.setdefault(row["w"], []).extend(row["defs"])
                self._defs[source.name] = table
        return self._defs

    def _load_syn(self):
        if self._syn is None:
            self._syn = {}
            for source in self.available("thesaurus"):
                table = {}
                for row in self.rows(source, "thesaurus"):
                    table.setdefault(row["w"], []).extend(row["syn"])
                self._syn[source.name] = table
        return self._syn

    def definitions(self, word: str) -> dict[str, list[str]]:
        """Every definition of ``word``, grouped by the dictionary it came from."""
        word = word.lower()
        return {name: table[word] for name, table in self._load_defs().items() if word in table}

    def synonyms(self, word: str, min_sources: int = 1) -> dict[str, int]:
        """Related words and how many thesauri list each. ``min_sources=2`` keeps only agreed ones."""
        word = word.lower()
        votes: dict[str, int] = {}
        for table in self._load_syn().values():
            for other in dict.fromkeys(table.get(word, [])):
                votes[other] = votes.get(other, 0) + 1
        return {other: n for other, n in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0])) if n >= min_sources}

    def phrases(self, kind: str) -> list[tuple[str, str]]:
        if kind not in PHRASE_KINDS:
            raise ValueError(f"{kind} is not a phrase kind")
        return [(source.name, row["p"]) for source in self.available(kind) for row in self.rows(source, kind)]

    def summary(self) -> list[dict]:
        out = []
        for source in self.sources:
            for kind in source.kinds:
                path = normalised_path(source, kind, self.root)
                rows = sum(1 for _ in _rows(path)) if path.is_file() else None
                out.append({"kind": kind, "licence": source.licence, "name": source.name, "rows": rows})
        return out
