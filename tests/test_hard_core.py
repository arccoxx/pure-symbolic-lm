"""Hard refusals: ambiguous spellings, bad affix joins, and contradictory edges."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.core.engine import Engine  # noqa: E402
from pslm.core.trace import canonical  # noqa: E402
from pslm.settings import Settings  # noqa: E402


def _trace_blob(result: dict) -> str:
    return " ".join(f"{step['id']} {step['detail']}" for step in result["trace"])


class HardCoreTests(unittest.TestCase):
    def test_homographs_are_unknown_and_list_both_pronunciations(self):
        engine = Engine(ROOT / "data" / "stack")
        expected = {
            "read": ("R EH D", "R IY D"),
            "lead": ("L EH D", "L IY D"),
            "wind": ("W AY N D", "W IH N D"),
        }
        for word, readings in expected.items():
            result = engine.answer("spelling-to-sound", word)
            self.assertEqual(result["output"], "unknown", word)
            self.assertEqual(result["status"], "unknown", word)
            blob = _trace_blob(result)
            for reading in readings:
                self.assertIn(reading, blob, word)

    def test_typo_affix_is_unknown_not_a_wrong_parse(self):
        engine = Engine(ROOT / "data" / "stack")
        result = engine.answer("word-composition", "happyness")
        self.assertEqual(result["output"], "unknown")
        self.assertNotEqual(result["output"], "happy+ness")
        self.assertFalse(any(step["id"] == "morph:root" and step["detail"] == "happy" for step in result["trace"]))
        legal = engine.answer("word-composition", "kindness")
        self.assertEqual(legal["output"], "kind+ness")
        self.assertEqual(engine.answer("word-composition", "unhappy")["output"], "un+happy")

    def test_injected_isa_contradiction_is_unknown_and_lists_both_edges(self):
        from pslm.stress.eval import fixture_engine

        real = (ROOT / "data" / "stack" / "corrections.jsonl").read_bytes()
        engine, _root = fixture_engine(ROOT / "data" / "stack")
        result = engine.answer("ontology", "pslfixa IsA")
        self.assertEqual(result["output"], "unknown")
        self.assertEqual(result["status"], "contradiction")
        blob = _trace_blob(result)
        self.assertIn("pslfixa IsA pslfixb", blob)
        self.assertIn("pslfixb IsA pslfixa", blob)
        self.assertEqual((ROOT / "data" / "stack" / "corrections.jsonl").read_bytes(), real)

    def test_core_never_imports_neural_code(self):
        banned_roots = {"torch", "numpy", "np"}
        banned_modules = {"pslm.neural", "pslm.hal", "pslm.baselines", "pslm.settings", "pslm.reservoir", "pslm.field"}
        for path in (ROOT / "pslm" / "core").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("cuda", text.lower())
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    root_name = name.split(".")[0]
                    self.assertNotIn(root_name, banned_roots, path.name)
                    self.assertFalse(any(name.startswith(mod) for mod in banned_modules), name)

    def test_neural_flag_defaults_off(self):
        self.assertFalse(Settings().neural_layer_enabled)

    def test_core_output_bit_identical_when_flag_flips(self):
        import sys as _sys

        for name in list(_sys.modules):
            if name == "pslm.neural" or name.startswith("pslm.neural."):
                del _sys.modules[name]
        from pslm.api import answer

        off = answer("word-composition", "replay")
        self.assertFalse(any(name.startswith("pslm.neural") for name in _sys.modules))
        on = answer(
            "word-composition",
            "replay",
            Settings(neural_layer_enabled=True, substrate="time_neurons"),
        )
        self.assertEqual(canonical(off), canonical(on["core"]))
        self.assertEqual(on["output"], off["output"])
