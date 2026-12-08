"""Readout over a frozen reservoir. The table is the only trained object.

Each position drives the reservoir with the current symbol and records
`(task, observation, symbol) -> next symbol`. `fit_stream` then keeps a
candidate only when the integer residual falls. The reservoir is not an
argument of that update.
"""

from __future__ import annotations

from pslm.selfsup.fit import FitResult
from pslm.selfsup.residual import magnitude, signed_residual


def drive_positions(reservoir, samples) -> list:
    found = []
    for sample in samples:
        state = reservoir.zeros()
        symbols = sample.symbols
        for index in range(len(symbols) - 1):
            state = reservoir.step(state, symbols[index])
            code = reservoir.observe(state)
            found.append(((sample.task, code, symbols[index]), symbols[index + 1]))
    return found


class ReservoirModel:
    def __init__(self, reservoir, result: FitResult):
        self.reservoir = reservoir
        self.result = result
        self.choices = dict(result.choices)

    def learned_parameters(self) -> int:
        return len(self.result.choices)

    def reservoir_units(self) -> int:
        return self.reservoir.size

    def predict(self, context):
        return self.choices.get(context)

    def answer_task(self, task: str, text: str) -> str:
        raw = text.strip().lower()
        if task == "spelling-to-sound":
            return self._generate(task, tuple(raw), 12, " ")
        if task == "word-composition":
            return self._generate(task, tuple(raw), 6, "+")
        if task == "phrasebook":
            return self._generate(task, tuple(raw.split()), 24, " ")
        if task == "ontology":
            parts = raw.split()
            if len(parts) != 2:
                return "unknown"
            state = self.reservoir.step(self.reservoir.zeros(), parts[0])
            state = self.reservoir.step(state, parts[1])
            nxt = self.predict((task, self.reservoir.observe(state), parts[1]))
            if nxt is None or nxt == "$":
                return "unknown"
            return nxt
        return "unknown"

    def _generate(self, task: str, prefix: tuple, limit: int, joiner: str) -> str:
        state = self.reservoir.zeros()
        symbols = list(prefix)
        for symbol in symbols:
            state = self.reservoir.step(state, symbol)
        state = self.reservoir.step(state, "|")
        symbols.append("|")
        emitted = []
        for _ in range(limit):
            nxt = self.predict((task, self.reservoir.observe(state), symbols[-1]))
            if nxt is None or nxt == "$" or nxt == "|":
                break
            emitted.append(nxt)
            state = self.reservoir.step(state, nxt)
            symbols.append(nxt)
        if not emitted:
            return "unknown"
        return joiner.join(emitted)


def miss_counts(model: ReservoirModel, samples) -> tuple:
    misses = 0
    total = 0
    for context, actual in drive_positions(model.reservoir, samples):
        total += 1
        misses += magnitude(signed_residual(model.predict(context), actual))
    return misses, total
