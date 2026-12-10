"""Computable versions of Ray Solomonoff's models of induction.

    from solomonoff_models import ContextTreeWeighting
    model = ContextTreeWeighting(depth=8).fit("0110110110110")
    model.predict_proba()        # {0: ..., 1: ...}

Every model has the same interface: fit, update, predict_proba, predict, bits,
score, generate. See README.md.
"""

from .base import SequenceModel, to_bits
from .ctw import ContextTreeWeighting
from .estimators import KTEstimator, LaplaceRule, MarkovModel
from .machine import OPS, program_bits, programs, run, well_formed
from .mixture import BayesMixture, FixedSource, squared_error_total
from .universal import LevinSearch, UniversalMixture

__version__ = "0.1.0"
__all__ = [
    "BayesMixture", "ContextTreeWeighting", "FixedSource", "KTEstimator", "LaplaceRule", "LevinSearch",
    "MarkovModel", "OPS", "SequenceModel", "UniversalMixture", "program_bits", "programs", "run",
    "squared_error_total", "to_bits", "well_formed",
]
