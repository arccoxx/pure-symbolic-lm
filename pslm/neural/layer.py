"""Apply one substrate to a finished core result. Does not call back into rules."""

from __future__ import annotations

from pslm.hal.backend import detect_backend
from pslm.neural.registry import get_substrate


def apply_neural(core: dict, substrate_name: str, device: str = "auto") -> dict:
    backend = detect_backend(device)
    substrate = get_substrate(substrate_name)(backend)
    info = substrate.run(core)
    info["backend"] = backend.as_dict()
    return {
        "core": core,
        "input": core["input"],
        "neural": info,
        "output": info["output"],
        "status": core["status"],
        "task": core["task"],
        "trace": core["trace"],
    }
