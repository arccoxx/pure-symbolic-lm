"""Affix rules over an explicit root list. The whole word is not memorized."""

from __future__ import annotations

from pslm.core.trace import step

# Longest affixes first so "ness" wins over "s".
PREFIXES = ("un", "re", "dis", "non", "pre", "mis")
SUFFIXES = ("ness", "less", "ing", "ed", "ly", "er", "est", "s")
# After a consonant+y these suffixes are spelled with i, not y (happy+ness = happiness).
Y_TO_I = {"ness", "less", "ly", "er", "est"}
VOWELS = set("aeiou")


def _consonant_y(root: str) -> bool:
    return len(root) > 2 and root.endswith("y") and root[-2] not in VOWELS


class Morphology:
    def __init__(self, roots: set[str]):
        self.roots = roots

    def _root_for_suffix(self, stem: str, suffix: str) -> str | None:
        if stem in self.roots:
            if suffix in Y_TO_I and _consonant_y(stem):
                return None
            return stem
        if suffix in Y_TO_I and stem.endswith("i"):
            candidate = stem[:-1] + "y"
            if _consonant_y(candidate) and candidate in self.roots:
                return candidate
        return None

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
                break
        suffix = ""
        for item in SUFFIXES:
            if stem.endswith(item) and len(stem) > len(item) + 1:
                suffix = item
                break
        if suffix:
            surface_stem = stem[: -len(suffix)]
            if suffix in Y_TO_I and _consonant_y(surface_stem) and surface_stem in self.roots:
                legal = surface_stem[:-1] + "i" + suffix
                traces.append(
                    step(
                        "morpheme",
                        "morph:typo",
                        f"{surface_stem}+{suffix} is not spelled {text}; legal form is {legal}",
                    )
                )
                return "unknown", "unknown", traces
            root = self._root_for_suffix(surface_stem, suffix)
        else:
            root = stem if stem in self.roots else None
        if root and (prefix or suffix):
            if prefix:
                traces.append(step("morpheme", f"morph:prefix:{prefix}", prefix))
            if suffix:
                traces.append(step("morpheme", f"morph:suffix:{suffix}", suffix))
            traces.append(step("morpheme", "morph:root", root))
            parts = [part for part in (prefix, root, suffix) if part]
            return "+".join(parts), "ok", traces
        traces.append(step("morpheme", "morph:unknown", text))
        return "unknown", "unknown", traces
