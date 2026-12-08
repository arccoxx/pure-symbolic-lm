"""Temporal operators as transitions on a finite list of states.

Each state is a set of packed propositions. `next` needs a successor state.
On an empty trace, `always` is vacuously true and `eventually` is false.
"""

from __future__ import annotations

from pslm.core.logic.bits import bitstring
from pslm.core.trace import step


def _guard(states: list[set[int]], conflicts: list[tuple[int, int]]) -> dict | None:
    for index, state in enumerate(states):
        for left, right in conflicts:
            if left in state and right in state:
                return {
                    "output": "unknown",
                    "status": "contradiction",
                    "trace": [
                        step("logic", "logic:contradict", f"{index}:{bitstring(left)}"),
                        step("logic", "logic:contradict", f"{index}:{bitstring(right)}"),
                    ],
                }
    return None


def next_holds(states: list[set[int]], atom: int, at: int = 0, conflicts: list[tuple[int, int]] | None = None) -> dict:
    blocked = _guard(states, conflicts or [])
    if blocked:
        return blocked
    nxt = at + 1
    if nxt >= len(states):
        return {
            "output": "unknown",
            "status": "unknown",
            "trace": [step("logic", "logic:next-missing", str(at))],
        }
    holds = atom in states[nxt]
    return {
        "output": "true" if holds else "false",
        "status": "ok",
        "trace": [step("logic", "logic:next", f"{nxt}:{bitstring(atom)}")],
    }


def always(states: list[set[int]], atom: int, conflicts: list[tuple[int, int]] | None = None) -> dict:
    blocked = _guard(states, conflicts or [])
    if blocked:
        return blocked
    if not states:
        return {"output": "true", "status": "ok", "trace": [step("logic", "logic:always-empty", "true")]}
    for index, state in enumerate(states):
        if atom not in state:
            return {
                "output": "false",
                "status": "ok",
                "trace": [step("logic", "logic:always", f"fails@{index}")],
            }
    return {"output": "true", "status": "ok", "trace": [step("logic", "logic:always", bitstring(atom))]}


def eventually(states: list[set[int]], atom: int, conflicts: list[tuple[int, int]] | None = None) -> dict:
    blocked = _guard(states, conflicts or [])
    if blocked:
        return blocked
    for index, state in enumerate(states):
        if atom in state:
            return {
                "output": "true",
                "status": "ok",
                "trace": [step("logic", "logic:eventually", f"{index}:{bitstring(atom)}")],
            }
    return {"output": "false", "status": "ok", "trace": [step("logic", "logic:eventually", "absent")]}


def until(states: list[set[int]], pending: int, goal: int, conflicts: list[tuple[int, int]] | None = None) -> dict:
    """True when some state has `goal` and every earlier state has `pending`."""
    blocked = _guard(states, conflicts or [])
    if blocked:
        return blocked
    for index, state in enumerate(states):
        if goal in state and all(pending in states[earlier] for earlier in range(index)):
            return {
                "output": "true",
                "status": "ok",
                "trace": [step("logic", "logic:until", f"goal@{index}")],
            }
        if pending not in state:
            return {
                "output": "false",
                "status": "ok",
                "trace": [step("logic", "logic:until", f"pending-fails@{index}")],
            }
    return {"output": "false", "status": "ok", "trace": [step("logic", "logic:until", "no-goal")]}
