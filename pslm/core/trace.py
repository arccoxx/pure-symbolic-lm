"""Canonical results and rule traces."""

from __future__ import annotations

import json


def step(layer: str, rule_id: str, detail: str) -> dict:
    return {"detail": detail, "id": rule_id, "layer": layer}


def result(task: str, text: str, output: str, status: str, trace: list[dict]) -> dict:
    return {
        "input": text,
        "output": output,
        "status": status,
        "task": task,
        "trace": trace,
    }


def canonical(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
