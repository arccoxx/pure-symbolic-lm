"""How a reservoir readout is combined with a symbolic answer.

The symbolic object passed in is not mutated.

1. Status ``contradiction`` is returned unchanged.
2. A homograph spelling is returned unchanged: output ``unknown``, and the
   trace still lists every stored reading.
3. On ``spelling-to-sound``, when the input is not a homograph, a readout
   string other than ``unknown`` replaces the symbolic pronunciation. Letter
   steps from the symbolic trace are kept, and one reservoir step is appended
   per emitted token. If the readout abstains, the symbolic answer stands,
   including a certain NRL reading and an ``unknown`` from a missing rule.
4. On every other task the symbolic answer stands. A next-symbol guess is not
   a witnessed phrase, parse, or edge, so it is not used to fill those tasks.
"""

from __future__ import annotations

from pslm.core.trace import result, step


def _copy_result(symbolic: dict) -> dict:
    copied = dict(symbolic)
    copied["trace"] = list(symbolic.get("trace") or [])
    if "candidates" in symbolic:
        copied["candidates"] = list(symbolic["candidates"])
    return copied


def combine_answer(symbolic: dict, task: str, text: str, generated: str, homograph: bool) -> dict:
    if symbolic.get("status") == "contradiction" or homograph:
        return _copy_result(symbolic)
    if task == "spelling-to-sound" and generated and generated != "unknown":
        letters = [item for item in symbolic.get("trace") or [] if item.get("layer") == "letter"]
        traces = list(letters)
        for index, token in enumerate(generated.split()):
            traces.append(step("reservoir", f"readout:{index}", token))
        payload = result(task, text, generated, "ok", traces)
        payload["candidates"] = [generated]
        return payload
    return _copy_result(symbolic)
