"""How the reservoir readout meets the symbolic core.

Rules, in order:

1. A contradiction is returned unchanged. The readout is not consulted.
2. A spelling with two or more homograph readings is returned unchanged:
   output `unknown`, status `unknown`, and the symbolic trace listing both
   readings. The readout is not consulted.
3. Unambiguous spelling-to-sound uses the readout when the readout commits a
   symbol string. If the readout abstains (`unknown`), the symbolic answer is
   returned, whether that answer is certain or itself `unknown`.
4. On every other task, a certain symbolic answer (status `ok`, output not
   `unknown`) is returned unchanged.
5. On word-composition, phrasebook, and ontology, a symbolic abstention may
   be filled by a committed readout. Define and describe stay with the
   symbolic core. A readout abstention leaves the symbolic unknown in place.

The readout never overrides step 1 or step 2. Certain non-spelling answers
are the symbolic core's. Spelling-to-sound is the task the previous
cybernetic core answered itself, so a committed readout is the answer there.
"""

from __future__ import annotations

from pslm.core.trace import result, step
from pslm.reservoir.artifact import latest_headline


def combine(engine, task: str, text: str, model) -> dict:
    symbolic = engine.answer(task, text)
    if symbolic.get("status") == "contradiction":
        return symbolic
    if task == "spelling-to-sound":
        readings = engine.homographs.get(text.strip().lower())
        if readings and len(readings) >= 2:
            return symbolic
        guess = model.answer_task(task, text)
        if guess and guess != "unknown":
            return _commit(symbolic, guess)
        return symbolic
    if symbolic.get("status") == "ok" and symbolic.get("output") != "unknown":
        return symbolic
    if task in {"word-composition", "phrasebook", "ontology"}:
        guess = model.answer_task(task, text)
        if guess and guess != "unknown":
            return _commit(symbolic, guess)
    return symbolic


def _commit(symbolic: dict, guess: str) -> dict:
    trace = list(symbolic["trace"])
    trace.append(step("reservoir", "readout", guess))
    payload = result(symbolic["task"], symbolic["input"], guess, "ok", trace)
    payload["candidates"] = [guess]
    return payload


def apply_reservoir(core_result: dict, task: str, text: str, engine, artifact=None) -> dict:
    model = latest_headline(artifact)
    if model is None:
        return core_result
    return combine(engine, task, text, model)
