"""Reservoir cybernetic core. The frozen symbolic core does not import this package.

The substrate is a fixed random dynamical system. Only the readout is trained,
and only by the residual-driven self-supervised loop.
"""

from pslm.reservoir.spec import ALIAS_OF, COMMON_V2, SWEEP, make_spec, make_spec_v2, mode_spec
from pslm.reservoir.substrate import Reservoir, ReservoirSpec
from pslm.reservoir.substrate_v2 import ONE, ReservoirSpecV2, ReservoirV2

__all__ = [
    "ALIAS_OF", "COMMON_V2", "ONE", "Reservoir", "ReservoirSpec", "ReservoirSpecV2", "ReservoirV2",
    "SWEEP", "make_spec", "make_spec_v2", "mode_spec",
]
