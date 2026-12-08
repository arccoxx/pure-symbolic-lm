"""Fit on the training stream only, then score witnesses from outside the fit."""

from __future__ import annotations

from pslm.selfsup.corpus import Corpus, Sample
from pslm.selfsup.fit import FitResult, fit_stream, positions_of, unambiguous_probe
from pslm.selfsup.predict import Table, next_symbol_accuracy, residual_of


def fit_corpus(corpus: Corpus, *, budget: int = 100000, max_epochs: int = 4) -> FitResult:
    corpus.begin_fit()
    try:
        positions = []
        for sample in corpus.training_stream():
            positions.extend(positions_of(sample.task, sample.symbols))
        probe = unambiguous_probe(positions)
        return fit_stream(positions, probe, budget=budget, max_epochs=max_epochs)
    finally:
        corpus.end_fit()


def witness_residuals(result: FitResult, witnesses: tuple[Sample, ...]) -> list[int]:
    """Residual of each epoch snapshot on the witness set. Not called during fit."""
    totals = []
    for snapshot in result.snapshots:
        probe = FitResult(
            choices=snapshot,
            audit=(),
            train_residual_per_epoch=(),
            snapshots=(),
            accepted=0,
            halt="",
            probe_matched=False,
        )
        totals.append(residual_of(Table(probe), witnesses))
    return totals


def train_accuracy(result: FitResult, samples: tuple[Sample, ...]) -> float | None:
    return next_symbol_accuracy(Table(result), samples)
