"""Definitions (Webster glosses) and short descriptions. Last correction wins."""

from __future__ import annotations

from pslm.core.trace import step


class Encyclopedia:
    def __init__(self, glosses: dict[str, str], descriptions: dict[str, str]):
        self.glosses = glosses
        self.descriptions = descriptions

    def define(self, word: str) -> tuple[str, str, list[dict]]:
        key = word.strip().lower()
        if key in self.glosses:
            return self.glosses[key], "ok", [step("dictionary", f"webster:{key}", key)]
        return "unknown", "unknown", [step("dictionary", "webster:miss", key)]

    def describe(self, word: str) -> tuple[str, str, list[dict]]:
        key = word.strip().lower()
        if key in self.descriptions:
            return self.descriptions[key], "ok", [step("encyclopedia", f"desc:{key}", key)]
        return "unknown", "unknown", [step("encyclopedia", "desc:miss", key)]
