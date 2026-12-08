"""Ordinal arithmetic below epsilon_0. Rule cases load from data/math."""

from __future__ import annotations

import ast
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.math.ordinals import OrdinalEngine  # noqa: E402

SAMPLES = ("0", "1", "2", "omega", "omega+1", "omega*2", "omega^2", "omega^omega")


class OrdinalTests(unittest.TestCase):
    def setUp(self):
        self.engine = OrdinalEngine.load()

    def test_rules_load_from_data_and_fire_in_the_trace(self):
        path = ROOT / "data" / "math" / "ordinal_rules.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        ids = [rule["id"] for rule in payload["rules"]]
        self.assertEqual(self.engine.rule_ids(), ids)
        self.assertIn("add-absorb", ids)
        self.assertIn("mul-right-power", ids)
        self.assertIn("exp-positive", ids)
        one_plus = self.engine.evaluate("1+omega")
        self.assertEqual(one_plus.status, "ok")
        self.assertIn("add-absorb", one_plus.trace)
        self.assertTrue(set(one_plus.trace) <= set(ids))
        powered = self.engine.evaluate("omega^2")
        self.assertTrue(any(rule_id.startswith("exp-") for rule_id in powered.trace))
        self.assertTrue(any(rule_id.startswith("mul-") for rule_id in self.engine.evaluate("omega*2").trace))

    def test_missing_rule_is_not_hardcoded(self):
        path = ROOT / "data" / "math" / "ordinal_rules.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["rules"] = [rule for rule in payload["rules"] if rule["id"] != "add-absorb"]
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "ordinal_rules.json"
            copy.write_text(json.dumps(payload), encoding="utf-8")
            engine = OrdinalEngine.load(copy)
            result = engine.evaluate("1+omega")
            self.assertEqual(result.status, "unknown")
            self.assertIsNone(result.value)

    def test_addition_and_multiplication_are_not_commutative(self):
        omega = self.engine.evaluate("omega")
        self.assertEqual(omega.status, "ok")
        self.assertEqual(self.engine.evaluate("1+omega").value, omega.value)
        self.assertNotEqual(self.engine.evaluate("omega+1").value, omega.value)
        self.assertEqual(self.engine.evaluate("2*omega").value, omega.value)
        self.assertNotEqual(self.engine.evaluate("omega*2").value, omega.value)
        self.assertEqual(self.engine.evaluate("omega*2").value, self.engine.evaluate("omega+omega").value)
        self.assertEqual(self.engine.evaluate("omega^0").value, self.engine.evaluate("1").value)
        self.assertEqual(self.engine.evaluate("omega^1").value, omega.value)
        self.assertEqual(self.engine.evaluate("omega^(1+1)").value, self.engine.evaluate("omega^2").value)
        self.assertNotEqual(self.engine.evaluate("omega^2").value, self.engine.evaluate("omega*2").value)

    def test_addition_and_multiplication_associate(self):
        for left, mid, right in itertools.product(SAMPLES, repeat=3):
            added_l = self.engine.evaluate(f"(({left})+({mid}))+({right})")
            added_r = self.engine.evaluate(f"({left})+(({mid})+({right}))")
            self.assertEqual(added_l.status, "ok", (left, mid, right))
            self.assertEqual(added_r.status, "ok", (left, mid, right))
            self.assertEqual(added_l.value, added_r.value, (left, mid, right, "add"))
            mul_l = self.engine.evaluate(f"(({left})*({mid}))*({right})")
            mul_r = self.engine.evaluate(f"({left})*(({mid})*({right}))")
            self.assertEqual(mul_l.status, "ok", (left, mid, right))
            self.assertEqual(mul_l.value, mul_r.value, (left, mid, right, "mul"))

    def test_epsilon_0_and_above_are_unknown(self):
        for expr in ("epsilon_0", "omega^epsilon_0", "epsilon_0+1", "1+epsilon_0", "epsilon_0*2", "2^epsilon_0"):
            result = self.engine.evaluate(expr)
            self.assertEqual(result.status, "unknown", expr)
            self.assertIsNone(result.value)

    def test_ordinal_module_stays_on_the_stdlib(self):
        path = ROOT / "pslm" / "math" / "ordinals.py"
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
                self.assertNotIn(name.split(".")[0], {"torch", "numpy", "np"})


if __name__ == "__main__":
    unittest.main()
