"""Mandatory MLP baseline. Not registered as a substrate.

One sequence decoder per task. Spelling-to-sound and word composition emit
the same symbol inventory as the gold strings. Lookup tasks emit a train
answer or unknown. They do not see the stack; the retrieval baseline does.
"""

from __future__ import annotations

from pslm.baselines.seq import SeqDecoder, split_gold
from pslm.hal.backend import Backend, detect_backend


class MLPBaseline:
    name = "mlp"

    def __init__(self, preference: str = "cpu"):
        self.backend: Backend = detect_backend("cpu" if preference == "auto" else preference)
        self.decoders = {task: SeqDecoder() for task in ("spelling-to-sound", "word-composition", "phrasebook", "ontology")}

    def parameter_count(self) -> int:
        return sum(decoder.parameter_count() for decoder in self.decoders.values())

    def fit(self, rows: list[dict]) -> None:
        grouped: dict[str, list[tuple[str, list[str]]]] = {task: [] for task in self.decoders}
        for row in rows:
            task = row["task"]
            if task not in grouped:
                continue
            grouped[task].append((row["input"], split_gold(task, row["gold"])))
        for task, pairs in grouped.items():
            if pairs:
                self.decoders[task].fit(pairs)

    def predict(self, task: str, text: str) -> str:
        decoder = self.decoders.get(task)
        if decoder is None:
            return "unknown"
        if task == "word-composition":
            return decoder.decode(text, limit=6, style="morph")
        if task == "spelling-to-sound":
            return decoder.decode(text, limit=12, style="phoneme")
        return decoder.decode(text, limit=1, style="label")
