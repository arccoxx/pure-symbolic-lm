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
    if (
        not current.cybernetic_enabled
        and not current.math_layer_enabled
        and not current.neural_layer_enabled
        and not current.self_supervised_enabled
        and not current.reservoir_enabled
    ):
        return core
    result = core
    if current.reservoir_enabled:
        from pslm.reservoir.combine import apply_reservoir

        result = apply_reservoir(result, task, text, engine())
    elif current.cybernetic_enabled:
        from pslm.core.cybernetic import apply_cybernetic

        result = apply_cybernetic(result, task, text, engine())
    if current.math_layer_enabled:
        from pslm.math.chomsky import annotate

        result = annotate(result)
    if current.neural_layer_enabled:
        from pslm.neural.layer import apply_neural

        result = apply_neural(result, current.substrate, current.device)
    if current.self_supervised_enabled:
        from pslm.selfsup.runtime import attach

        result = attach(result, core)
    return result
