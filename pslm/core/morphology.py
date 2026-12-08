"""Affix rules over an explicit root list. The whole word is not memorized."""

from __future__ import annotations

from pslm.core.trace import step

# Longest affixes first so "ness" wins over "s".
PREFIXES = ("un", "re", "dis", "non", "pre", "mis")
SUFFIXES = ("ness", "less", "ing", "ed", "ly", "er", "est", "s")


class Morphology:
    def __init__(self, roots: set[str]):
        self.roots = roots

    def compose(self, word: str) -> tuple[str, str, list[dict]]:
        text = word.strip().lower()
        traces: list[dict] = []
        if not text or not text.isalpha():
            return "unknown", "unknown", [step("morpheme", "morph:reject", text)]
        if text in self.roots:
            traces.append(step("morpheme", "morph:root", text))
            return text, "ok", traces
        prefix = ""
        stem = text
        for item in PREFIXES:
            if text.startswith(item) and len(text) > len(item) + 1:
                prefix = item
                stem = text[len(item) :]
                traces.append(step("morpheme", f"morph:prefix:{item}", item))
                break
        suffix = ""
        root = stem
        for item in SUFFIXES:
            if stem.endswith(item) and len(stem) > len(item) + 1:
                suffix = item
                root = stem[: -len(item)]
                traces.append(step("morpheme", f"morph:suffix:{item}", item))
                break
        if root in self.roots and (prefix or suffix):
            traces.append(step("morpheme", "morph:root", root))
            parts = [p for p in (prefix, root, suffix) if p]
            return "+".join(parts), "ok", traces
        traces.append(step("morpheme", "morph:unknown", text))
        return "unknown", "unknown", traces
