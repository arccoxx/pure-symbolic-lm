"""The transformer substrate may only emit a core candidate, and only on a tie."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.core.engine import Engine  # noqa: E402
from pslm.neural.layer import apply_neural, prepare  # noqa: E402
from pslm.neural.registry import SUBSTRATES, get_substrate  # noqa: E402
from pslm.settings import Settings  # noqa: E402


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class TransformerRouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(ROOT / "data" / "stack")
        cls.train = _rows(ROOT / "data" / "train" / "train_v2.jsonl")
        cls.router = prepare("transformer", "cpu", cls.engine, cls.train)

    def test_transformer_is_a_substrate_and_mlp_is_not(self):
        self.assertIn("transformer", SUBSTRATES)
        self.assertNotIn("mlp", SUBSTRATES)
        with self.assertRaises(KeyError):
            get_substrate("mlp")

    def test_single_candidate_and_confident_rule_stay_with_the_core(self):
        cat = self.engine.answer("spelling-to-sound", "cat")
        wrapped = apply_neural(cat, "transformer", substrate=self.router)
        self.assertEqual(wrapped["output"], cat["output"])
        self.assertEqual(cat["output"], "K AE T")
        tough = self.engine.answer("spelling-to-sound", "tough")
        routed = apply_neural(tough, "transformer", substrate=self.router)
        self.assertEqual(tough["output"], "T AH F")
        self.assertEqual(routed["output"], "T AH F")
        self.assertEqual(self.router.last_decision, "confident")

    def test_ambiguous_and_contradictory_answers_stay_unknown(self):
        for word in ("read", "lead", "wind"):
            core = self.engine.answer("spelling-to-sound", word)
            routed = apply_neural(core, "transformer", substrate=self.router)
            self.assertEqual(core["output"], "unknown")
            self.assertEqual(routed["output"], "unknown")
            self.assertIn(routed["output"], core["candidates"])

    def test_hybrid_output_is_always_a_core_candidate(self):
        held = _rows(ROOT / "data" / "heldout" / "heldout_v2.jsonl")
        stress = _rows(ROOT / "data" / "stress" / "stress.jsonl")
        for row in held + stress:
            core = self.engine.answer(row["task"], row["input"])
            routed = apply_neural(core, "transformer", substrate=self.router)
            self.assertIn(routed["output"], core["candidates"], row.get("input"))

    def test_flag_default_still_skips_the_router(self):
        self.assertFalse(Settings().neural_layer_enabled)
        for name in list(sys.modules):
            if name == "pslm.neural" or name.startswith("pslm.neural."):
                del sys.modules[name]
        from pslm.api import answer

        answer("word-composition", "replay")
        self.assertFalse(any(name.startswith("pslm.neural") for name in sys.modules))
