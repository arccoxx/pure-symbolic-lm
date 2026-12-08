"""Optional API attachment. Imported only when the flag is on."""

from __future__ import annotations


def attach(result: dict, core: dict) -> dict:
    """Keep the frozen core object and add a sibling. Do not edit core."""
    if result is core:
        return {
            "core": core,
            "output": core["output"],
            "self_supervised": {"enabled": True, "learned_float_parameters": 0},
        }
    wrapped = dict(result)
    wrapped["self_supervised"] = {"enabled": True, "learned_float_parameters": 0}
    return wrapped
