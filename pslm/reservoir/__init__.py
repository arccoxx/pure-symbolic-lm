"""Fixed random reservoir. The frozen core does not import this package.

Only the readout is trained, and only by the integer residual loop in
`pslm.selfsup`. The recurrent map is generated from a seed and then frozen.
"""

from pslm.reservoir.substrate import HEADLINE, SWEEP, Reservoir

__all__ = ["HEADLINE", "Reservoir", "SWEEP"]
