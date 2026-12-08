"""ConceptNet-style one-hop traversal. Edges are interned integer triples."""

from __future__ import annotations

from pslm.core.trace import step


class Ontology:
    def __init__(self, strings: list[str], edges: list[tuple[int, int, int]]):
        self.strings = strings
        self.id_of = {text: index for index, text in enumerate(strings)}
        self.forward: dict[tuple[int, int], list[int]] = {}
        for subj, rel, obj in edges:
            self.forward.setdefault((subj, rel), []).append(obj)
        for key in self.forward:
            self.forward[key] = sorted(set(self.forward[key]))

    def traverse(self, text: str) -> tuple[str, str, list[dict]]:
        parts = text.strip().split()
        if len(parts) != 2:
            return "unknown", "unknown", [step("ontology", "onto:bad-query", text)]
        subj, rel = parts[0].lower(), parts[1]
        sid = self.id_of.get(subj)
        rid = self.id_of.get(rel)
        if sid is None or rid is None:
            return "unknown", "unknown", [step("ontology", "onto:miss", f"{subj} {rel}")]
        objects = self.forward.get((sid, rid), [])
        if not objects:
            return "unknown", "unknown", [step("ontology", "onto:miss", f"{subj} {rel}")]
        names = [self.strings[index] for index in objects]
        detail = f"{subj} {rel} -> {'|'.join(names)}"
        return "|".join(names), "ok", [step("ontology", f"onto:{rel}", detail)]
