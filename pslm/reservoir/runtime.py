"""API attachment. Imported only when a reservoir flag is on.

No fitted readout file means the symbolic answer is kept and nested under
``core``. The substrate is never trained here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pslm.reservoir.readout import ReadoutModel


def artifact_path() -> Path:
    override = os.environ.get("PSLM_RESERVOIR_ARTIFACT", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "data" / "reservoir" / "readouts.jsonl"


def latest_model() -> ReadoutModel | None:
    path = artifact_path()
    if not path.exists():
        return None
    last = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            last = json.loads(line)
    if not last or "choices" not in last:
        return None
    return ReadoutModel.from_record(last)


def _wrap_unfitted(core_result: dict) -> dict:
    wrapped = dict(core_result)
    wrapped["trace"] = list(core_result.get("trace") or [])
    if "candidates" in core_result:
        wrapped["candidates"] = list(core_result["candidates"])
    wrapped["core"] = core_result
    wrapped["reservoir"] = {
        "enabled": True,
        "learned_float_parameters": 0,
        "learned_parameters": 0,
        "loaded": False,
    }
    return wrapped


def apply_reservoir(core_result: dict, task: str, text: str, engine, model: ReadoutModel | None = None) -> dict:
    del task, text
    chosen = model if model is not None else latest_model()
    if chosen is None:
        return _wrap_unfitted(core_result)
    answered = chosen.answer(engine, core_result["task"], core_result["input"])
    return answered
