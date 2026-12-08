"""Propositions packed into a 32-bit field.

Layout, high bits first:

    predicate (8) | subject (12) | object (12)

Id 0 is reserved and is never assigned to a symbol. Entity names share one
intern table, so the same word has one id as a subject and as an object.
Predicate names have their own table.

Overflow does not wrap and does not truncate. `intern` returns None when the
next id would not fit (`predicate >= 256` or `entity >= 4096`). Callers turn
that into `unknown` plus a `logic:overflow` trace step.
"""

from __future__ import annotations

from pslm.core.trace import step

PREDICATE_BITS = 8
SUBJECT_BITS = 12
OBJECT_BITS = 12
PREDICATE_LIMIT = 1 << PREDICATE_BITS
ENTITY_LIMIT = 1 << SUBJECT_BITS
SUBJECT_SHIFT = OBJECT_BITS
PREDICATE_SHIFT = OBJECT_BITS + SUBJECT_BITS


class InternTable:
    def __init__(self):
        self.predicates: dict[str, int] = {}
        self.predicate_names: dict[int, str] = {}
        self.entities: dict[str, int] = {}
        self.entity_names: dict[int, str] = {}

    def predicate(self, name: str) -> int | None:
        return self._intern(name, self.predicates, self.predicate_names, PREDICATE_LIMIT)

    def entity(self, name: str) -> int | None:
        return self._intern(name, self.entities, self.entity_names, ENTITY_LIMIT)

    def _intern(self, name: str, forward: dict[str, int], back: dict[int, str], limit: int) -> int | None:
        text = str(name)
        if text in forward:
            return forward[text]
        nxt = len(forward) + 1
        if nxt >= limit:
            return None
        forward[text] = nxt
        back[nxt] = text
        return nxt

    def pack(self, predicate: str, subject: str, obj: str) -> int | None:
        pred = self.predicate(predicate)
        subj = self.entity(subject)
        obj_id = self.entity(obj)
        if pred is None or subj is None or obj_id is None:
            return None
        return (pred << PREDICATE_SHIFT) | (subj << SUBJECT_SHIFT) | obj_id

    def unpack(self, value: int) -> tuple[str, str, str] | None:
        pred = (value >> PREDICATE_SHIFT) & (PREDICATE_LIMIT - 1)
        subj = (value >> SUBJECT_SHIFT) & (ENTITY_LIMIT - 1)
        obj = value & (ENTITY_LIMIT - 1)
        if pred not in self.predicate_names or subj not in self.entity_names or obj not in self.entity_names:
            return None
        return self.predicate_names[pred], self.entity_names[subj], self.entity_names[obj]


def bitstring(value: int) -> str:
    return f"{value & 0xFFFFFFFF:032b}"


def overflow_result(detail: str) -> dict:
    return {
        "output": "unknown",
        "status": "unknown",
        "trace": [step("logic", "logic:overflow", detail)],
    }


class Model:
    """Finite set of true propositions, plus explicit conflicting pairs."""

    def __init__(self, table: InternTable, atoms: set[int] | None = None, conflicts: list[tuple[int, int]] | None = None):
        self.table = table
        self.atoms = set(atoms or [])
        self.conflicts = list(conflicts or [])

    def contradictory_pair(self) -> tuple[int, int] | None:
        for left, right in self.conflicts:
            if left in self.atoms and right in self.atoms:
                return left, right
        return None

    def guard(self) -> dict | None:
        pair = self.contradictory_pair()
        if pair is None:
            return None
        left, right = pair
        return {
            "output": "unknown",
            "status": "contradiction",
            "trace": [
                step("logic", "logic:contradict", bitstring(left)),
                step("logic", "logic:contradict", bitstring(right)),
            ],
        }
