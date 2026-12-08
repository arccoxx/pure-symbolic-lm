"""First-order folds over a finite entity domain.

`forall` is AND across the domain. `exists` is OR. An empty domain makes
`forall` true and `exists` false. A domain entity that cannot be packed is
`unknown` with `logic:overflow`.
"""

from __future__ import annotations

from pslm.core.logic.bits import overflow_result
from pslm.core.logic.propositional import atom_holds, conj, disj
from pslm.core.trace import step


def forall(model, predicate: str, obj: str, domain: list[str]) -> dict:
    return _fold(model, predicate, obj, domain, conj, empty="true", op="forall")


def exists(model, predicate: str, obj: str, domain: list[str]) -> dict:
    return _fold(model, predicate, obj, domain, disj, empty="false", op="exists")


def _fold(model, predicate: str, obj: str, domain: list[str], combine, empty: str, op: str) -> dict:
    blocked = model.guard()
    if blocked:
        return blocked
    if not domain:
        return {
            "output": empty,
            "status": "ok",
            "trace": [step("logic", f"logic:{op}-empty", empty)],
        }
    acc = None
    for name in domain:
        packed = model.table.pack(predicate, name, obj)
        if packed is None:
            return overflow_result(f"{predicate} {name} {obj}")
        current = atom_holds(model, packed)
        acc = current if acc is None else combine(acc, current)
        if acc["status"] == "contradiction":
            return acc
    acc["trace"] = acc["trace"] + [step("logic", f"logic:{op}", acc["output"])]
    return acc
