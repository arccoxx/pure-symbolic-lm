"""Rank core candidates. The core object is not rewritten."""

from __future__ import annotations

from pslm.hal.backend import detect_backend
from pslm.neural.rank import Ranker, fit_ranker
from pslm.neural.registry import get_substrate


def prepare(substrate_name: str, device: str, engine, train_rows: list[dict]):
    backend = detect_backend(device)
    substrate = get_substrate(substrate_name)(backend)
    substrate.ranker = Ranker()
    fit_ranker(substrate.ranker, engine.rules.candidates, train_rows)
    return substrate


def apply_neural(core: dict, substrate_name: str, device: str = "auto", substrate=None) -> dict:
    backend = detect_backend(device)
    if substrate is None:
        substrate = get_substrate(substrate_name)(backend)
        substrate.ranker = Ranker()
    info = substrate.run(core)
    candidates = list(core.get("candidates") or ([core["output"]] if core.get("status") == "ok" else []))
    # An unknown or contradiction from the core is not a candidate to re-rank into a guess.
    if core.get("status") != "ok":
        chosen = core.get("output", "unknown")
        status = core["status"]
    elif not candidates:
        chosen = "unknown"
        status = "unknown"
    else:
        chosen = substrate.ranker.choose(candidates)
        status = "unknown" if chosen == "unknown" else core["status"]
    info["backend"] = backend.as_dict()
    info["candidates"] = candidates
    info["chosen"] = chosen
    info["output"] = chosen
    info["learned_parameters"] = substrate.parameter_count() + len(substrate.ranker.weights)
    info["ranker_fitted"] = substrate.ranker.fitted
    return {
        "core": core,
        "input": core["input"],
        "neural": info,
        "output": chosen,
        "status": status,
        "task": core["task"],
        "trace": core["trace"],
    }
