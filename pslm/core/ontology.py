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
        self.added: dict[tuple[str, str], list[str]] = {}
        self.contradictions: dict[tuple[str, str], str] = {}

    def apply_records(self, records: list[dict]) -> None:
        """Overlay append-only correction records. Does not rewrite the log."""
        for row in records:
            if row.get("kind") != "ontology":
                continue
            subj = str(row.get("s", "")).lower()
            rel = str(row.get("r", ""))
            op = row.get("op")
            if op == "contradict":
                self.contradictions[(subj, rel)] = row.get("k", f"{subj} {rel}")
                continue
            if op == "add":
                obj = str(row.get("o", "")).lower()
                if subj and rel and obj:
                    bucket = self.added.setdefault((subj, rel), [])
                    if obj not in bucket:
                        bucket.append(obj)

    def neighbors(self, subj: str, rel: str) -> list[tuple[str, bool]]:
        found: list[tuple[str, bool]] = []
        sid = self.id_of.get(subj)
        rid = self.id_of.get(rel)
        if sid is not None and rid is not None:
            for index in self.forward.get((sid, rid), []):
                found.append((self.strings[index], False))
        for obj in self.added.get((subj, rel), []):
            found.append((obj, True))
        return found

    def correction_cycle_edges(self, start: str, rel: str) -> list[tuple[str, str]]:
        """Edges of a cycle through start that uses at least one correction."""
        seen = set()
        stack: list[tuple[str, bool, int, list[tuple[str, str]]]] = [(start, False, 0, [])]
        while stack:
            node, used, depth, path = stack.pop()
            if depth > 12:
                continue
            for nxt, from_correction in self.neighbors(node, rel):
                now = used or from_correction
                edge = (node, nxt)
                if nxt == start and now and depth > 0:
                    return path + [edge]
                state = (nxt, now)
                if state in seen:
                    continue
                seen.add(state)
                stack.append((nxt, now, depth + 1, path + [edge]))
        return []

    def traverse(self, text: str) -> tuple[str, str, list[dict]]:
        parts = text.strip().split()
        if len(parts) != 2:
            return "unknown", "unknown", [step("ontology", "onto:bad-query", text)]
        subj, rel = parts[0].lower(), parts[1]
        if (subj, rel) in self.contradictions:
            edges = self.added.get((subj, rel), [])
            traces = [step("ontology", "onto:contradict", f"{subj} {rel} {obj}") for obj in edges]
            if not traces:
                traces = [step("ontology", "onto:contradict", self.contradictions[(subj, rel)])]
            return "unknown", "contradiction", traces
        if (self.added or self.contradictions) and rel in {"IsA", "PartOf"}:
            cycle = self.correction_cycle_edges(subj, rel)
            if cycle:
                traces = [step("ontology", "onto:cycle", f"{left} {rel} {right}") for left, right in cycle]
                return "unknown", "contradiction", traces
        names = []
        seen = set()
        for obj, _from_correction in self.neighbors(subj, rel):
            if obj not in seen:
                seen.add(obj)
                names.append(obj)
        names.sort()
        if not names:
            return "unknown", "unknown", [step("ontology", "onto:miss", f"{subj} {rel}")]
        detail = f"{subj} {rel} -> {'|'.join(names)}"
        return "|".join(names), "ok", [step("ontology", f"onto:{rel}", detail)]
