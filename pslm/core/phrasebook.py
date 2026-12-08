"""Exact phrase lookup. Keys are casefolded. Missing keys are unknown."""

from __future__ import annotations

from pslm.core.trace import step


class Phrasebook:
    def __init__(self, entries: dict[str, str]):
        self.entries = entries

    def lookup(self, text: str) -> tuple[str, str, list[dict]]:
        key = " ".join(text.strip().lower().split())
        if key in self.entries:
            return self.entries[key], "ok", [step("phrase", f"phrase:{key}", key)]
        return "unknown", "unknown", [step("phrase", "phrase:miss", key)]
