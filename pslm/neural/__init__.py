"""Optional neural layer. The symbolic core does not import this package."""

from pslm.neural.registry import SUBSTRATES, get_substrate

__all__ = ["SUBSTRATES", "get_substrate"]
