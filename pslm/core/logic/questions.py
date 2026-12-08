"""Questions are patterns with variables. A miss is `unknown`, not a guess."""

from __future__ import annotations

from pslm.core.logic.bits import bitstring
from pslm.core.trace import step

VAR = None


def ask(model, predicate: str, subject: str | None, obj: str | None) -> dict:
    blocked = model.guard()
    if blocked:
        return blocked
    pred_id = model.table.predicate(predicate) if predicate is not None else None
    if predicate is not None and pred_id is None:
        return {
            "output": "unknown",
            "status": "unknown",
            "trace": [step("logic", "logic:overflow", predicate)],
        }
    bindings = []
    traces = []
    for atom in sorted(model.atoms):
        names = model.table.unpack(atom)
        if names is None:
            continue
        pred, subj, obj_name = names
        if predicate is not None and pred != predicate:
            continue
        if subject is not None and subj != subject:
            continue
        if obj is not None and obj_name != obj:
            continue
        bindings.append({"object": obj_name, "predicate": pred, "subject": subj})
        traces.append(step("logic", "logic:bind", bitstring(atom)))
    if not bindings:
        return {
            "output": "unknown",
            "status": "unknown",
            "trace": [step("logic", "logic:no-binding", f"{predicate} {subject} {obj}")],
        }
    objects = sorted({row["object"] for row in bindings})
    return {
        "bindings": bindings,
        "output": "|".join(objects),
        "status": "ok",
        "trace": traces,
    }
