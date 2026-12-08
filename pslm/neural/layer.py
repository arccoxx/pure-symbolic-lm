"""Rank core candidates. The core object is not rewritten."""

from __future__ import annotations

from pslm.hal.backend import detect_backend
from pslm.neural.rank import Ranker, fit_ranker
from pslm.neural.registry import get_substrate


class _NoWeights:
    """Keeps the benchmark's learned-count formula from adding a second copy."""

    weights: list[float] = []
    fitted = True


def prepare(substrate_name: str, device: str, engine, train_rows: list[dict]):
    backend = detect_backend(device)
    substrate = get_substrate(substrate_name)(backend)
    if getattr(substrate, "routes_candidates", False):
        substrate.fit(engine, train_rows)
        substrate.ranker = _NoWeights()
        return substrate
    substrate.ranker = Ranker()
    fit_ranker(substrate.ranker, engine.rules.candidates, train_rows)
    return substrate


def apply_neural(core: dict, substrate_name: str, device: str = "auto", substrate=None) -> dict:
    backend = detect_backend(device)
    if substrate is None:
        substrate = get_substrate(substrate_name)(backend)
        if getattr(substrate, "routes_candidates", False):
            substrate.ranker = _NoWeights()
            substrate.ranker.fitted = False
        else:
            substrate.ranker = Ranker()
    info = substrate.run(core) if hasattr(substrate, "run") else {"substrate": substrate_name, "output": core["output"]}
    candidates = list(core.get("candidates") or ([core["output"]] if core.get("status") == "ok" else []))
    if getattr(substrate, "routes_candidates", False):
        chosen = substrate.route(core)
    elif core.get("status") != "ok":
        # An unknown or contradiction from the core is not a candidate to re-rank into a guess.
        chosen = core.get("output", "unknown")
    elif not candidates:
        chosen = "unknown"
    else:
        chosen = substrate.ranker.choose(candidates, core=core)
    allowed = []
    for item in candidates + [core.get("output", "unknown")]:
        if item and item not in allowed:
            allowed.append(item)
    if chosen not in allowed:
        chosen = core.get("output", "unknown") if core.get("output", "unknown") in allowed else (allowed[0] if allowed else "unknown")
    status = core["status"] if chosen == core.get("output") else ("unknown" if chosen == "unknown" else "ok")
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
