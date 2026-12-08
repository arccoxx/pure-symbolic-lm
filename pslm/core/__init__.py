"""Frozen symbolic core. Importing this package must not import torch, numpy, or pslm.neural."""

from pslm.core.engine import Engine

__all__ = ["Engine"]
