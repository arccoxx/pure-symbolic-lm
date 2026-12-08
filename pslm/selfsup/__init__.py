"""Self-supervised mode. The frozen core does not import this package.

Decisions use integer counts and discrete tables. There are no gradient steps
and no learned floats.
"""

from pslm.selfsup.fit import FitResult, fit_stream
from pslm.selfsup.residual import magnitude, signed_residual

__all__ = ["FitResult", "fit_stream", "magnitude", "signed_residual"]
