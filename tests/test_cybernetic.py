"""Cybernetic core: reified rules, signed residuals, discrete fitting, fixed point.

The residual used for acceptance is a non-negative integer (token edit distance).
Every accepted change strictly decreases it, so the number of accepted changes
is at most the starting residual and the search terminates.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.bench.run import MODES, append_dated_section  # noqa: E402
from pslm.core.cybernetic import (  # noqa: E402
    GUARD_CATALOG,
    CyberneticCore,
    align_tokens,
    residual_magnitude,
)
from pslm.core.engine import Engine  # noqa: E402
from pslm.core.trace import canonical  # noqa: E402
from pslm.settings import Settings  # noqa: E402


def _phoneme_ids(payload: dict) -> list[str]:
    return [step["id"] for step in payload["trace"] if step["layer"] == "phoneme"]


class ResidualTests(unittest.TestCase):
    def test_signed_alignment_ops(self):
        substitution = align_tokens(["K", "AE", "D"], ["K", "AE", "T"], ["r", "r", "r"])
        subs = [op for op in substitution if op["kind"] == "sub"]
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0]["sign"], 1)
        self.assertEqual(subs[0]["rule_id"], "r")
        self.assertEqual(subs[0]["hyp"], "D")
        self.assertEqual(subs[0]["ref"], "T")

        deletion = align_tokens(["K", "AE"], ["K", "AE", "T"], ["r", "r"])
        deleted = [op for op in deletion if op["kind"] == "del"]
        self.assertEqual(len(deleted), 1)
        self.assertEqual(deleted[0]["sign"], -1)
        self.assertEqual(deleted[0]["ref"], "T")

        insertion = align_tokens(["K", "AE", "T", "S"], ["K", "AE", "T"], ["r", "r", "r", "s"])
        inserted = [op for op in insertion if op["kind"] == "ins"]
        self.assertEqual(len(inserted), 1)
        self.assertEqual(inserted[0]["sign"], 1)
        self.assertEqual(inserted[0]["rule_id"], "s")
        self.assertEqual(inserted[0]["hyp"], "S")

    def test_magnitude_is_nonnegative_integer_edit_distance(self):
        self.assertEqual(residual_magnitude("K AE T", "K AE T"), 0)
        self.assertEqual(residual_magnitude("K AE D", "K AE T"), 1)
        self.assertEqual(residual_magnitude("unknown", "K AE T"), 3)
        self.assertIsInstance(residual_magnitude("K AE D", "K AE T"), int)
        self.assertGreaterEqual(residual_magnitude("ZZ", "K AE T"), 0)


class SelfModelTests(unittest.TestCase):
    def test_rules_are_reified_data_with_priority_metadata(self):
        core = CyberneticCore.from_stack(ROOT / "data" / "stack")
        rows = core.inspect()
        self.assertGreaterEqual(len(rows), 300)
        self.assertIn("nrl:A:0", [row["id"] for row in rows])
        for row in rows[:5]:
            self.assertIsInstance(row["priority"], int)
            self.assertIsInstance(row["enabled"], bool)
            self.assertIsInstance(row["guards"], list)
            self.assertTrue(row["enabled"])
            self.assertIn("raw", row)
        model = json.loads(json.dumps(core.to_model()))
        shadow = CyberneticCore.from_model(model)
        self.assertEqual(shadow.actual("phone").output, core.actual("phone").output)
        self.assertEqual(core.predict("phone").output, core.actual("phone").output)
        self.assertEqual(residual_magnitude(core.predict("cat").output, core.actual("cat").output), 0)
        self.assertEqual(core.learned_parameters(), 0)

    def test_unfitted_spelling_matches_the_frozen_rules(self):
        core = CyberneticCore.from_stack(ROOT / "data" / "stack")
        engine = Engine(ROOT / "data" / "stack")
        held = [
            json.loads(line)
            for line in (ROOT / "data" / "heldout" / "heldout_v2.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        for row in held:
            if row["task"] != "spelling-to-sound":
                continue
            got = core.answer(engine, row["task"], row["input"])
            base = engine.answer(row["task"], row["input"])
            self.assertEqual(got["output"], base["output"], row["input"])
            self.assertEqual(got["status"], base["status"], row["input"])
            self.assertEqual(_phoneme_ids(got), _phoneme_ids(base), row["input"])

    def test_ambiguous_inputs_stay_unknown_with_a_trace(self):
        core = CyberneticCore.from_stack(ROOT / "data" / "stack")
        engine = Engine(ROOT / "data" / "stack")
        expected = {"read": ("R EH D", "R IY D"), "lead": ("L EH D", "L IY D"), "wind": ("W AY N D", "W IH N D")}
        for word, readings in expected.items():
            got = core.answer(engine, "spelling-to-sound", word)
            self.assertEqual(got["output"], "unknown", word)
            self.assertEqual(got["status"], "unknown", word)
            blob = " ".join(step["detail"] for step in got["trace"])
            for reading in readings:
                self.assertIn(reading, blob, word)
            self.assertEqual(canonical(got), canonical(engine.answer("spelling-to-sound", word)))

    def test_flag_off_is_bit_identical_to_the_frozen_core(self):
        self.assertFalse(Settings().cybernetic_enabled)
        self.assertFalse(Settings().math_layer_enabled)
        for name in list(sys.modules):
            if name == "pslm.core.cybernetic" or name.startswith("pslm.math"):
                del sys.modules[name]
        from pslm.api import answer

        engine = Engine(ROOT / "data" / "stack")
        for task, text in (
            ("spelling-to-sound", "cat"),
            ("word-composition", "unhappy"),
            ("phrasebook", "thank you"),
        ):
            self.assertEqual(canonical(answer(task, text)), canonical(engine.answer(task, text)))
        self.assertFalse(any(name.startswith("pslm.math") for name in sys.modules))
        on = answer("spelling-to-sound", "read", Settings(cybernetic_enabled=True))
        self.assertEqual(on["output"], "unknown")
        self.assertEqual(on["status"], "unknown")

    def test_guard_catalog_is_finite_and_closed(self):
        ids = [guard["id"] for guard in GUARD_CATALOG]
        self.assertEqual(
            ids,
            [
                "left_word_initial",
                "left_vowel",
                "left_consonant",
                "right_word_final",
                "right_vowel",
                "right_consonant",
            ],
        )
        self.assertEqual(len(ids), len(set(ids)))
        core = CyberneticCore.from_table({"A": ["[A]=/AE/"]})
        with self.assertRaises(ValueError):
            core.add_guard("nrl:A:0", "not-a-guard")

    def test_core_module_stays_on_the_stdlib(self):
        path = ROOT / "pslm" / "core" / "cybernetic.py"
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("cuda", text.lower())
        self.assertNotIn("heldout", text.lower())
        self.assertNotIn("stress", text.lower())
        tree = ast.parse(text)
        banned_roots = {"torch", "numpy", "np"}
        banned_modules = {"pslm.neural", "pslm.hal", "pslm.baselines", "pslm.settings", "pslm.reservoir", "pslm.field"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                self.assertNotIn(name.split(".")[0], banned_roots)
                self.assertFalse(any(name.startswith(mod) for mod in banned_modules), name)


class FittingTests(unittest.TestCase):
    def _table(self):
        return {"Q": ["[CAT]=/K AE D/", "[CAT]=/K AE T/"]}

    def test_accepted_change_strictly_decreases_residual_and_halts_at_a_fixed_point(self):
        core = CyberneticCore.from_table(self._table())
        rows = [{"task": "spelling-to-sound", "input": "cat", "gold": "K AE T"}]
        before = core.actual("cat")
        self.assertEqual(before.output, "K AE D")
        ops = align_tokens(before.output.split(), ["K", "AE", "T"], before.token_rules)
        self.assertTrue(any(op["kind"] == "sub" and op["rule_id"] == "nrl:Q:0" for op in ops))
        report = core.fit(rows, budget=8, probe=rows)
        self.assertEqual(report["status"], "fixed_point")
        self.assertTrue(report["probe_consistent"])
        self.assertTrue(report["table_unchanged"])
        self.assertGreater(report["adjustment_count"], 0)
        self.assertIsInstance(report["residual_before"], int)
        self.assertIsInstance(report["residual_after"], int)
        self.assertGreaterEqual(report["residual_before"], 0)
        self.assertEqual(report["residual_after"], 0)
        self.assertLess(report["residual_after"], report["residual_before"])
        self.assertLessEqual(len(report["audit"]), report["residual_before"])
        self.assertEqual(report["learned_parameters"], 0)
        self.assertGreater(report["fitted_table_bytes"], 0)
        self.assertEqual(core.actual("cat").output, "K AE T")
        self.assertEqual(core.predict("cat").output, core.actual("cat").output)
        for entry in report["audit"]:
            self.assertIn(entry["op"], {"demote", "promote", "disable", "enable", "guard"})
            self.assertIn("priority", entry["before"])
            self.assertIn("enabled", entry["before"])
            self.assertIn("guards", entry["before"])
            self.assertNotEqual(entry["before"], entry["after"])
            self.assertIsInstance(entry["residual_delta"], int)
            self.assertLess(entry["residual_delta"], 0)
            self.assertEqual(entry["residual_after"], entry["residual_before"] + entry["residual_delta"])
            self.assertGreaterEqual(entry["residual_after"], 0)
            self.assertIn("rule_id", entry)

    def test_zero_budget_exhausts_without_a_change(self):
        core = CyberneticCore.from_table(self._table())
        rows = [{"task": "spelling-to-sound", "input": "cat", "gold": "K AE T"}]
        report = core.fit(rows, budget=0, probe=rows)
        self.assertEqual(report["status"], "budget_exhausted")
        self.assertEqual(report["adjustment_count"], 0)
        self.assertEqual(report["audit"], [])
        self.assertEqual(report["residual_before"], report["residual_after"])
        self.assertGreater(report["residual_before"], 0)
        self.assertEqual(core.actual("cat").output, "K AE D")

    def test_a_table_that_already_matches_gold_accepts_nothing(self):
        core = CyberneticCore.from_table(self._table())
        rows = [{"task": "spelling-to-sound", "input": "cat", "gold": "K AE D"}]
        report = core.fit(rows, budget=8, probe=rows)
        self.assertEqual(report["status"], "fixed_point")
        self.assertEqual(report["adjustment_count"], 0)
        self.assertEqual(core.actual("cat").output, "K AE D")
        self.assertTrue(report["probe_consistent"])

    def test_fitted_artifact_is_append_only_and_hashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tables.jsonl"
            core = CyberneticCore.from_table(self._table())
            rows = [{"task": "spelling-to-sound", "input": "cat", "gold": "K AE T"}]
            report = core.fit(rows, budget=8, artifact=path)
            first = path.read_bytes()
            self.assertTrue(first.endswith(b"\n"))
            record = json.loads(first.decode("utf-8").splitlines()[0])
            self.assertEqual(record["sha256"], report["sha256"])
            digest = hashlib.sha256(
                json.dumps(record["rules"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            self.assertEqual(digest, record["sha256"])
            again = CyberneticCore.from_table(self._table())
            again.fit(rows, budget=1, artifact=path)
            second = path.read_bytes()
            self.assertTrue(second.startswith(first))
            self.assertGreater(len(second.splitlines()), len(first.splitlines()))

    def test_fitting_does_not_mutate_the_frozen_engine(self):
        engine = Engine(ROOT / "data" / "stack")
        before = engine.rules.translate("cat")
        core = CyberneticCore.from_stack(ROOT / "data" / "stack")
        train = [
            json.loads(line)
            for line in (ROOT / "data" / "train" / "cybernetic_train.jsonl").read_text(encoding="utf-8").splitlines()
            if line and json.loads(line)["task"] == "spelling-to-sound"
        ][:12]
        core.fit(train, budget=2)
        self.assertEqual(engine.rules.translate("cat"), before)
        self.assertEqual(engine.answer("spelling-to-sound", "cat")["output"], before[0])


class TrainingSplitTests(unittest.TestCase):
    def test_training_split_is_documented_and_disjoint(self):
        manifest_path = ROOT / "data" / "train" / "cybernetic_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        path = ROOT / "data" / "train" / "cybernetic_train.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(digest, manifest["sha256"])
        self.assertIn("train_v2.jsonl", manifest["source"])
        source_bytes = (ROOT / "data" / "train" / "train_v2.jsonl").read_bytes()
        self.assertEqual(manifest["source_sha256"], hashlib.sha256(source_bytes).hexdigest())
        self.assertGreater(len(manifest["provenance"]), 40)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        keys = {(row["task"], row["input"]) for row in rows}
        self.assertEqual(len(keys), len(rows))
        for name in (
            "data/heldout/heldout.jsonl",
            "data/heldout/heldout_v2.jsonl",
            "data/stress/stress.jsonl",
        ):
            other_rows = [
                json.loads(line)
                for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
                if line
            ]
            other = {(row["task"], row["input"]) for row in other_rows}
            self.assertTrue(keys.isdisjoint(other), name)
        source_rows = [
            json.loads(line)
            for line in (ROOT / "data" / "train" / "train_v2.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        source_keys = {(row["task"], row["input"]) for row in source_rows}
        self.assertTrue(keys <= source_keys)

    def test_modes_keep_mlp_and_add_cybernetic_comparison(self):
        self.assertIn("cybernetic", MODES)
        self.assertIn("mlp", MODES)
        self.assertIn("math", MODES)
        self.assertIn("symbolic", MODES)
        self.assertTrue((ROOT / "pslm" / "baselines" / "mlp.py").exists())

    def test_benchmark_section_appends_without_rewriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "BENCHMARKS.md"
            path.write_text("# Benchmarks\n\nold row\n", encoding="utf-8")
            before = path.read_bytes()
            append_dated_section(path, "\n## 2026-12-08 cybernetic core\n\nnew\n")
            after = path.read_bytes()
            self.assertTrue(after.startswith(before))
            self.assertIn(b"old row", after)
            self.assertIn(b"cybernetic core", after)


if __name__ == "__main__":
    unittest.main()
