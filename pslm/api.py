"""Public entry. Neural code is imported only when the flag is on."""

from __future__ import annotations

from pslm.core.engine import Engine
from pslm.settings import Settings

_ENGINE: Engine | None = None


def engine() -> Engine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine()
    return _ENGINE


def answer(task: str, text: str, settings: Settings | None = None) -> dict:
    current = settings or Settings()
    core = engine().answer(task, text)
    if not current.neural_layer_enabled:
        return core
    from pslm.neural.layer import apply_neural

    return apply_neural(core, current.substrate, current.device)
