"""Propositional AND, OR, and NOT over packed atoms.

NOT is the complement inside a finite domain the caller supplies. There is no
complement against the full 2^32 space: omitting the domain is `unknown`.
"""

from __future__ import annotations

from pslm.core.logic.bits import bitstring
from pslm.core.trace import step


def _blocked(model) -> dict | None:
    return model.guard()


def atom_holds(model, value: int) -> dict:
    blocked = _blocked(model)
    if blocked:
        return blocked
    holds = value in model.atoms
    return {
        "output": "true" if holds else "false",
        "status": "ok",
        "trace": [step("logic", "logic:atom", bitstring(value))],
    }


def conj(left: dict, right: dict) -> dict:
    return _combine(left, right, "and", both=True)


def disj(left: dict, right: dict) -> dict:
    return _combine(left, right, "or", both=False)


def neg(value: dict, domain: set[int] | None, atom: int | None = None) -> dict:
    if value["status"] == "contradiction":
        return value
    if domain is None:
        return {
            "output": "unknown",
            "status": "unknown",
            "trace": value["trace"] + [step("logic", "logic:negation-needs-domain", "")],
        }
    if atom is not None and atom not in domain:
        return {
            "output": "unknown",
            "status": "unknown",
            "trace": value["trace"] + [step("logic", "logic:outside-domain", bitstring(atom))],
        }
    flipped = "false" if value["output"] == "true" else "true" if value["output"] == "false" else "unknown"
    status = "ok" if flipped in {"true", "false"} else value["status"]
    return {
        "output": flipped,
        "status": status,
        "trace": value["trace"] + [step("logic", "logic:not", flipped)],
    }


def _combine(left: dict, right: dict, op: str, both: bool) -> dict:
    for side in (left, right):
        if side["status"] == "contradiction":
            return side
    if left["output"] == "unknown" or right["output"] == "unknown":
        output = "unknown"
        status = "unknown"
    elif both:
        output = "true" if left["output"] == "true" and right["output"] == "true" else "false"
        status = "ok"
    else:
        output = "true" if left["output"] == "true" or right["output"] == "true" else "false"
        status = "ok"
    return {
        "output": output,
        "status": status,
        "trace": left["trace"] + right["trace"] + [step("logic", f"logic:{op}", output)],
    }
