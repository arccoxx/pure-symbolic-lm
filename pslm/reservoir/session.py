"""Fit the readout on the training stream. The reservoir bytes stay put."""

from __future__ import annotations

from pslm.reservoir.readout import drive_positions
from pslm.selfsup.fit import fit_stream, unambiguous_probe


def fit_reservoir(corpus, reservoir, *, budget: int = 100000, max_epochs: int = 4):
    before = reservoir.canonical_bytes()
    corpus.begin_fit()
    try:
        positions = drive_positions(reservoir, corpus.training_stream())
        probe = unambiguous_probe(positions)
        result = fit_stream(positions, probe, budget=budget, max_epochs=max_epochs)
    finally:
        corpus.end_fit()
    if reservoir.canonical_bytes() != before:
        raise RuntimeError("reservoir bytes changed during training")
    return result
