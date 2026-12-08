"""Chomsky hierarchy as loadable recognizers.

A single finite string is trivially regular. Tier labels are relative to the
loaded grammar library. RE membership is only semi-decidable: a Turing
machine that does not accept inside its step budget returns unknown, never
a wrongful reject.
"""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.core.trace import canonical  # noqa: E402
from pslm.math.chomsky import Library, annotate, classify  # noqa: E402
from pslm.settings import Settings  # noqa: E402


class HierarchyTests(unittest.TestCase):
    def setUp(self):
        self.library = Library.load()

    def test_each_tier_has_a_loaded_example(self):
        tiers = {grammar.tier for grammar in self.library.recognizers()}
        self.assertEqual(
            tiers,
            {"regular", "context-free", "context-sensitive", "recursively-enumerable"},
        )
        self.assertEqual(self.library.get("a_star_b_star").accepts("aaab"), "accept")
        self.assertEqual(self.library.get("a_star_b_star").accepts("ba"), "reject")
        self.assertEqual(self.library.get("a_star_b_star").accepts(""), "accept")
        self.assertEqual(self.library.get("ab_star").accepts("abab"), "accept")
        self.assertEqual(self.library.get("ab_star").accepts("aabb"), "reject")
        self.assertEqual(self.library.get("a_n_b_n").accepts("aaabbb"), "accept")
        self.assertEqual(self.library.get("a_n_b_n").accepts("ab"), "accept")
        self.assertEqual(self.library.get("a_n_b_n").accepts("aab"), "reject")
        self.assertEqual(self.library.get("a_n_b_n_c_n").accepts("abc"), "accept")
        self.assertEqual(self.library.get("a_n_b_n_c_n").accepts("aabbcc"), "accept")
        self.assertEqual(self.library.get("a_n_b_n_c_n").accepts("aaabbbccc"), "accept")
        self.assertEqual(self.library.get("a_n_b_n_c_n").accepts("aabb"), "reject")
        self.assertEqual(self.library.get("tm_an_bn_cn").accepts("abc"), "accept")
        self.assertEqual(self.library.get("tm_an_bn_cn").accepts("aabbcc"), "accept")
        self.assertEqual(self.library.get("tm_an_bn_cn").accepts("ab"), "reject")
        self.assertEqual(self.library.get("tm_x_plus").accepts("xxx"), "accept")
        self.assertEqual(self.library.get("tm_x_plus").accepts("xy"), "reject")

    def test_canonical_non_membership(self):
        # a^n b^n is a subset of a*b*, so that one regular example accepts the
        # witness. Every other loaded regular recognizer must reject it.
        # a^n b^n c^n is outside every loaded regular and context-free grammar.
        witness = "aaabbb"
        regular = [grammar for grammar in self.library.recognizers() if grammar.tier == "regular"]
        self.assertGreaterEqual(len(regular), 2)
        self.assertEqual(self.library.get("a_star_b_star").accepts(witness), "accept")
        rejected = [grammar for grammar in regular if grammar.id != "a_star_b_star"]
        self.assertTrue(rejected)
        for grammar in rejected:
            self.assertNotEqual(grammar.accepts(witness), "accept", grammar.id)
        separated = "aaabbbccc"
        for grammar in self.library.recognizers():
            if grammar.tier in {"regular", "context-free"}:
                self.assertNotEqual(grammar.accepts(separated), "accept", grammar.id)
        self.assertEqual(self.library.get("a_n_b_n_c_n").accepts(separated), "accept")

    def test_english_fragments_use_pos_tags(self):
        self.assertEqual(self.library.get("det_noun").accepts("the station"), "accept")
        self.assertEqual(self.library.get("det_noun").accepts("the cat a dog"), "accept")
        self.assertNotEqual(self.library.get("det_noun").accepts("the cat sees a dog"), "accept")
        self.assertEqual(self.library.get("np_vp").accepts("the cat sees a dog"), "accept")
        self.assertEqual(self.library.get("np_vp").accepts("i need a doctor"), "accept")
        self.assertEqual(self.library.get("wh_question").accepts("where is the station"), "accept")
        self.assertNotEqual(self.library.get("np_vp").accepts("where is the station"), "accept")

    def test_classification_is_the_lowest_loaded_tier(self):
        regular = classify("aaab", self.library)
        self.assertEqual(regular["tier"], "regular")
        self.assertEqual(regular["grammar"], "a_star_b_star")
        self.assertTrue(regular["relative_to_library"])
        sentence = classify("the cat sees a dog", self.library)
        self.assertEqual(sentence["tier"], "context-free")
        self.assertEqual(sentence["grammar"], "np_vp")
        sensitive = classify("aaabbbccc", self.library)
        self.assertEqual(sensitive["tier"], "context-sensitive")
        self.assertEqual(sensitive["grammar"], "a_n_b_n_c_n")
        enumerable = classify("xxx", self.library)
        self.assertEqual(enumerable["tier"], "recursively-enumerable")
        self.assertEqual(enumerable["grammar"], "tm_x_plus")
        missing = classify("ba", self.library)
        self.assertEqual(missing["tier"], "unknown")
        self.assertIsNone(missing["grammar"])
        self.assertIn("semi-decidable", missing["note"])
        self.assertIn("trivially regular", (ROOT / "pslm" / "math" / "chomsky.py").read_text(encoding="utf-8").lower())

    def test_re_budget_never_rejects_wrongly(self):
        machine = self.library.get("tm_x_plus")
        self.assertEqual(machine.accepts("x" * 40, step_budget=2), "unknown")
        self.assertNotEqual(machine.accepts("x" * 40, step_budget=2), "reject")
        self.assertEqual(machine.accepts("xy", step_budget=20), "reject")
        stalled = classify("x" * 40, self.library, step_budget=2)
        self.assertNotEqual(stalled["tier"], "recursively-enumerable")

    def test_labeled_tier_set_matches_the_library(self):
        rows = [
            json.loads(line)
            for line in (ROOT / "data" / "math" / "tier_labels.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        self.assertGreaterEqual(len(rows), 8)
        for row in rows:
            got = classify(row["input"], self.library)
            self.assertEqual(got["tier"], row["gold_tier"], row["id"])
            self.assertEqual(got["grammar"], row["gold_grammar"], row["id"])

    def test_math_flag_writes_an_audit_and_stays_off_by_default(self):
        self.assertFalse(Settings().math_layer_enabled)
        for name in list(sys.modules):
            if name == "pslm.math" or name.startswith("pslm.math."):
                del sys.modules[name]
        from pslm.api import answer

        off = answer("phrasebook", "where is the station")
        self.assertNotIn("audit", off)
        self.assertFalse(any(name.startswith("pslm.math") for name in sys.modules))
        on = answer("phrasebook", "where is the station", Settings(math_layer_enabled=True))
        self.assertEqual(on["output"], off["output"])
        self.assertEqual(on["status"], off["status"])
        self.assertTrue(any(step["id"] == "math:chomsky" for step in on["audit"]))
        self.assertIn("context-free", on["audit"][0]["detail"])
        self.assertIn("wh_question", on["audit"][0]["detail"])
        self.assertIn("library-relative", on["audit"][0]["detail"])
        stripped = {key: value for key, value in on.items() if key != "audit"}
        self.assertEqual(canonical(off), canonical(stripped))
        annotated = annotate({"input": "the station", "output": "ok", "status": "ok", "task": "phrasebook", "trace": []})
        self.assertEqual(annotated["output"], "ok")
        self.assertEqual(annotated["audit"][0]["layer"], "audit")

    def test_math_sources_stay_on_the_stdlib(self):
        banned = {"torch", "numpy", "np"}
        for path in (ROOT / "pslm" / "math").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("cuda", text.lower(), path.name)
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.split(".")[0], banned, path.name)


if __name__ == "__main__":
    unittest.main()
