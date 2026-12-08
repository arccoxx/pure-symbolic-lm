"""Process settings. The symbolic core does not import this module."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Default off. The core never reads these flags.
    neural_layer_enabled: bool = False
    # Default off. The core never reads this flag. Self-supervised fitting
    # lives in pslm.selfsup and is not a neural substrate.
    self_supervised_enabled: bool = False
    substrate: str = "time_neurons"
    device: str = "auto"
    # Forward cybernetic mode. Alias of the reservoir (see docs/RESERVOIR_CORE.md).
    # Default off. The symbolic core does not read this flag.
    cybernetic_enabled: bool = False
    # Historical explicit rule table from the pre-reservoir cybernetic core.
    cybernetic_v1_enabled: bool = False
    # Same substrate as cybernetic_enabled. Default off.
    reservoir_enabled: bool = False
    math_layer_enabled: bool = False
    # Default off. The symbolic core does not read this flag. The matrix
    # module is imported only when the flag is on.
    hybrid_matrix_enabled: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        enabled = os.environ.get("PSLM_NEURAL", "0").strip().lower() in {"1", "true", "on", "yes"}
        substrate = os.environ.get("PSLM_SUBSTRATE", "time_neurons").strip() or "time_neurons"
        device = os.environ.get("PSLM_DEVICE", "auto").strip() or "auto"
        cybernetic = os.environ.get("PSLM_CYBERNETIC", "0").strip().lower() in {"1", "true", "on", "yes"}
        cybernetic_v1 = os.environ.get("PSLM_CYBERNETIC_V1", "0").strip().lower() in {"1", "true", "on", "yes"}
        reservoir = os.environ.get("PSLM_RESERVOIR", "0").strip().lower() in {"1", "true", "on", "yes"}
        math_layer = os.environ.get("PSLM_MATH", "0").strip().lower() in {"1", "true", "on", "yes"}
        hybrid = os.environ.get("PSLM_HYBRID", "0").strip().lower() in {"1", "true", "on", "yes"}
        return cls(
            neural_layer_enabled=enabled,
            substrate=substrate,
            device=device,
            cybernetic_enabled=cybernetic,
            cybernetic_v1_enabled=cybernetic_v1,
            reservoir_enabled=reservoir,
            math_layer_enabled=math_layer,
            hybrid_matrix_enabled=hybrid,
        )
