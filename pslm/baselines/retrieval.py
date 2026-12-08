"""Lookup baseline that reads the same stack as the symbolic core.

Phrasebook and ontology answers come from the engine. Spelling-to-sound and
word composition stay with the learned MLP, which does not receive those tables.
"""

from __future__ import annotations

from pslm.baselines.mlp import MLPBaseline


class RetrievalBaseline:
    name = "retrieval"

    def __init__(self, engine, preference: str = "cpu"):
        self.engine = engine
        self.mlp = MLPBaseline(preference)

    def parameter_count(self) -> int:
        return self.mlp.parameter_count()

    def fit(self, rows: list[dict]) -> None:
        learned = [row for row in rows if row["task"] in {"spelling-to-sound", "word-composition"}]
        self.mlp.fit(learned)

    def predict(self, task: str, text: str) -> str:
        if task in {"phrasebook", "ontology", "define", "describe"}:
            return self.engine.answer(task, text)["output"]
        return self.mlp.predict(task, text)
