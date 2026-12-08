"""Read ontology edges as packed propositions. Cycles stay contradictions."""

from __future__ import annotations

from pslm.core.logic.bits import InternTable, Model, bitstring
from pslm.core.ontology import Ontology
from pslm.core.trace import step


def model_from_ontology(ontology: Ontology, relations: tuple[str, ...] = ("IsA", "PartOf", "UsedFor", "RelatedTo")) -> tuple[Model, list[dict]]:
    table = InternTable()
    atoms: set[int] = set()
    traces = []
    wanted = set(relations)
    for (sid, rid), objects in ontology.forward.items():
        relation = ontology.strings[rid]
        if relation not in wanted:
            continue
        subject = ontology.strings[sid]
        for oid in objects:
            obj = ontology.strings[oid]
            packed = table.pack(relation, subject, obj)
            if packed is None:
                traces.append(step("logic", "logic:overflow", f"{subject} {relation} {obj}"))
                continue
            atoms.add(packed)
            traces.append(step("logic", "logic:edge", f"{subject} {relation} {obj}"))
    conflicts = _isa_conflicts(table, atoms)
    for left, right in conflicts:
        traces.append(step("logic", "logic:contradict", bitstring(left)))
        traces.append(step("logic", "logic:contradict", bitstring(right)))
    return Model(table, atoms, conflicts), traces


def _isa_conflicts(table: InternTable, atoms: set[int]) -> list[tuple[int, int]]:
    edges: dict[tuple[str, str], int] = {}
    for atom in atoms:
        names = table.unpack(atom)
        if names is None or names[0] != "IsA":
            continue
        _pred, subj, obj = names
        edges[(subj, obj)] = atom
    conflicts = []
    seen = set()
    for (subj, obj), atom in edges.items():
        back = edges.get((obj, subj))
        if back is None:
            continue
        key = tuple(sorted((atom, back)))
        if key in seen:
            continue
        seen.add(key)
        conflicts.append((atom, back))
    return conflicts
