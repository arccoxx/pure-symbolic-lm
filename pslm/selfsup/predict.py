"""Task strings from a fitted discrete table. Unseen contexts abstain."""

from __future__ import annotations

from pslm.selfsup.corpus import Sample
from pslm.selfsup.fit import Context, FitResult, positions_of
from pslm.selfsup.residual import magnitude, signed_residual


class Table:
    def __init__(self, result: FitResult):
        self.choices = dict(result.choices)
        self.result = result

    def predict(self, context: Context) -> str | None:
        return self.choices.get(context)

    def continue_from(self, task: str, prefix: tuple[str, ...], limit: int) -> str:
        symbols = list(prefix) + ["|"]
        emitted: list[str] = []
        for _ in range(limit):
            index = len(symbols) - 1
            prev2 = symbols[index - 1] if index else ""
            nxt = self.predict((task, prev2, symbols[index]))
            if nxt is None or nxt == "$" or nxt == "|":
                break
            emitted.append(nxt)
            symbols.append(nxt)
        if task == "spelling-to-sound":
            return " ".join(emitted) if emitted else "unknown"
        if task == "word-composition":
            return "+".join(emitted) if emitted else "unknown"
        if task == "phrasebook":
            return " ".join(emitted) if emitted else "unknown"
        if task == "ontology":
            return emitted[0] if emitted else "unknown"
        return "unknown"

    def answer(self, task: str, text: str) -> str:
        raw = text.strip().lower()
        if task == "spelling-to-sound":
            return self.continue_from(task, tuple(raw), 12)
        if task == "word-composition":
            return self.continue_from(task, tuple(raw), 6)
        if task == "phrasebook":
            return self.continue_from(task, tuple(raw.split()), 24)
        if task == "ontology":
            parts = raw.split()
            if len(parts) != 2:
                return "unknown"
            nxt = self.predict((task, parts[0], parts[1]))
            if nxt is None or nxt == "$":
                return "unknown"
            return nxt
        return "unknown"


def residual_of(table: Table, samples: tuple[Sample, ...]) -> int:
    total = 0
    for sample in samples:
        for context, actual in positions_of(sample.task, sample.symbols):
            total += magnitude(signed_residual(table.predict(context), actual))
    return total


def next_symbol_accuracy(table: Table, samples: tuple[Sample, ...]) -> float | None:
    correct = 0
    total = 0
    for sample in samples:
        for context, actual in positions_of(sample.task, sample.symbols):
            total += 1
            if table.predict(context) == actual:
                correct += 1
    if total == 0:
        return None
    return correct / total
