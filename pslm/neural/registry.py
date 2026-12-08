"""Substrate registry. The MLP baseline is intentionally absent."""

from __future__ import annotations

from pslm.neural.continuum import ContinuumMatrix
from pslm.neural.hyperfields import Hyperfields
from pslm.neural.time_neurons import TimeNeurons
from pslm.neural.transformer_router import TransformerRouter

SUBSTRATES = {
    "time_neurons": TimeNeurons,
    "continuum": ContinuumMatrix,
    "hyperfields": Hyperfields,
    "transformer": TransformerRouter,
}


def get_substrate(name: str):
    if name == "mlp" or name not in SUBSTRATES:
        raise KeyError(f"{name} is not a neural substrate")
    return SUBSTRATES[name]
