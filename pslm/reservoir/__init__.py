"""Reservoir cybernetic core. The frozen symbolic core does not import this package.

The substrate is a fixed random dynamical system. Only the readout is trained,
and only by the residual-driven self-supervised loop.
"""

from pslm.reservoir.spec import ALIAS_OF, SWEEP, make_spec, mode_spec
from pslm.reservoir.substrate import Reservoir, ReservoirSpec

__all__ = ["ALIAS_OF", "Reservoir", "ReservoirSpec", "SWEEP", "make_spec", "mode_spec"]
