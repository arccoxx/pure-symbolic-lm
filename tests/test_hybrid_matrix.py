"""Hybridization matrix: every mode, train-only router, deterministic traces.

The router fit must not read held-out v2 or the stress file. Ambiguous
spellings stay unknown on every mode that consults the symbolic core.
"""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.core.engine import Engine  # noqa: E402
from pslm.core.trace import canonical  # noqa: E402
from pslm.hybrid_matrix import (  # noqa: E402
    FIELD_BASELINES,
    HEADLINE,
    MODES,
    POLICIES,
    EvaluationView,
    HybridMatrix,
)
from pslm.reservoir.substrate import ReservoirSpec  # noqa: E402
from pslm.settings import Settings  # noqa: E402


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _trace_blob(result: dict) -> str:
    return " ".join(f"{step['id']} {step['detail']}" for step in result["trace"])


SMALL_RESERVOIR = ReservoirSpec(
    size=8,
    density_millis=100,
    seed=0,
    leak_num=0,
    leak_den=1,
    gain_shift=3,
    code_bits=4,
    clip=15,
    input_gain=2,
)

# Standalone field baselines that do not consult the homograph table.
NAIVE_GUESSES = {"mlp", "tiny_transformer", "self_supervised", "retrieval"}


class HybridMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(ROOT / "data" / "stack")
        train = _rows(ROOT / "data" / "train" / "train_v2.jsonl")
        cls.train = [row for row in train if row["task"] == "spelling-to-sound"][:4]
        cls.train += [row for row in train if row["task"] == "word-composition"][:2]
        cls.train += [row for row in train if row["task"] == "phrasebook"][:1]
        cls.train += [row for row in train if row["task"] == "ontology"][:1]
        cls.heldout = _rows(ROOT / "data" / "heldout" / "heldout_v2.jsonl")
        cls.stress = _rows(ROOT / "data" / "stress" / "stress.jsonl")
        cls.view = EvaluationView([dict(row) for row in cls.heldout + cls.stress])
        cls.matrix = HybridMatrix(cls.engine)
        cls.matrix.fit(
            [dict(row) for row in cls.train],
            cls.view,
            v1_budget=0,
            reservoir_spec=SMALL_RESERVOIR,
        )

    def test_every_mode_has_a_documented_policy(self):
        self.assertIn("symbolic", MODES)
        self.assertIn("mlp", MODES)
        self.assertIn("tiny_transformer", MODES)
        self.assertIn("cybernetic_v1", MODES)
        self.assertIn("cybernetic_reservoir", MODES)
        self.assertIn("self_supervised", MODES)
        self.assertIn("symbolic+time_neurons", MODES)
        self.assertIn("symbolic+continuum", MODES)
        self.assertIn("symbolic+hyperfields", MODES)
        self.assertIn("symbolic+transformer", MODES)
        self.assertIn("retrieval", MODES)
        self.assertIn("meta_router", MODES)
        self.assertIn("symbolic+mlp:abstain", MODES)
        self.assertIn("symbolic+mlp:confidence", MODES)
        self.assertIn("symbolic+tiny_transformer:abstain", MODES)
        self.assertIn("symbolic+tiny_transformer:confidence", MODES)
        self.assertIn("symbolic+cybernetic_v1:defer", MODES)
        self.assertIn("symbolic+cybernetic_reservoir:defer", MODES)
        self.assertIn("symbolic+cybernetic_reservoir:replace", MODES)
        self.assertEqual(set(POLICIES), set(MODES))
        self.assertEqual(FIELD_BASELINES, ("mlp", "tiny_transformer", "cybernetic_v1"))
        self.assertEqual(HEADLINE, "cybernetic_reservoir")
        for text in POLICIES.values():
            self.assertGreater(len(text), 20)

    def test_every_mode_answers_on_cpu(self):
        probes = (
            ("spelling-to-sound", "cat"),
            ("spelling-to-sound", "read"),
            ("word-composition", "kindness"),
            ("word-composition", "happyness"),
            ("phrasebook", "good morning"),
            ("ontology", "cat IsA"),
        )
        for mode in MODES:
            for task, text in probes:
                result = self.matrix.answer(mode, task, text)
                self.assertEqual(result["task"], task)
                self.assertEqual(result["input"], text)
                self.assertIn(result["status"], {"ok", "unknown", "contradiction"})
                self.assertTrue(result["output"])
                self.assertEqual(result["audit"]["mode"], mode)
                self.assertIn("reason", result["audit"])
                self.assertTrue(result["trace"])
                self.assertEqual(result["trace"][-1]["layer"], "hybrid")

    def test_ambiguous_spellings_stay_unknown_when_the_mode_consults_the_core(self):
        expected = {
            "read": ("R EH D", "R IY D"),
            "lead": ("L EH D", "L IY D"),
            "wind": ("W AY N D", "W IH N D"),
        }
        for mode in MODES:
            if mode in NAIVE_GUESSES:
                continue
            for word, readings in expected.items():
                result = self.matrix.answer(mode, "spelling-to-sound", word)
                self.assertEqual(result["output"], "unknown", mode + " " + word)
                self.assertEqual(result["status"], "unknown", mode)
                blob = _trace_blob(result)
                for reading in readings:
                    self.assertIn(reading, blob, mode + " " + word)

    def test_confident_symbolic_answer_is_kept_by_abstain_policies(self):
        core = self.engine.answer("spelling-to-sound", "cat")
        self.assertEqual(core["output"], "K AE T")
        for mode in (
            "symbolic",
            "symbolic+mlp:abstain",
            "symbolic+mlp:confidence",
            "symbolic+tiny_transformer:abstain",
            "symbolic+tiny_transformer:confidence",
            "symbolic+cybernetic_v1:defer",
            "symbolic+cybernetic_reservoir:defer",
        ):
            result = self.matrix.answer(mode, "spelling-to-sound", "cat")
            self.assertEqual(result["output"], "K AE T", mode)
            self.assertEqual(result["status"], "ok", mode)

    def test_reservoir_replace_matches_the_headline_mode(self):
        for text in ("cat", "read", "dog", "happyness"):
            task = "word-composition" if text == "happyness" else "spelling-to-sound"
            left = self.matrix.answer("cybernetic_reservoir", task, text)
            right = self.matrix.answer("symbolic+cybernetic_reservoir:replace", task, text)
            self.assertEqual(left["output"], right["output"])
            self.assertEqual(left["status"], right["status"])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(KeyError):
            self.matrix.answer("symbolic+mlp", "spelling-to-sound", "cat")

    def test_same_input_repeats_the_output_and_the_trace(self):
        for mode in MODES:
            first = self.matrix.answer(mode, "spelling-to-sound", "cat")
            second = self.matrix.answer(mode, "spelling-to-sound", "cat")
            self.assertEqual(canonical(first), canonical(second), mode)
        routed = self.matrix.answer("meta_router", "word-composition", "kindness")
        self.assertIn("choice", routed["audit"])
        self.assertIn(routed["audit"]["choice"], MODES)
        self.assertNotEqual(routed["audit"]["choice"], "meta_router")
        self.assertIn("reason", routed["audit"])

    def test_router_counts_its_own_table_plus_every_callee(self):
        report = self.matrix.parameter_report()
        own = report["own"]["learned_parameters"]
        callee = sum(item["learned_parameters"] for item in report["components"].values())
        self.assertGreater(own, 0)
        self.assertEqual(report["learned_parameters"], own + callee)
        self.assertGreaterEqual(
            report["table_bytes"],
            report["own"]["table_bytes"] + sum(item["table_bytes"] for item in report["components"].values()),
        )
        self.assertIn("mlp", report["components"])
        self.assertIn("tiny_transformer", report["components"])
        self.assertIn("cybernetic_v1", report["components"])
        self.assertIn("cybernetic_reservoir", report["components"])
        self.assertIn("self_supervised", report["components"])
        self.assertEqual(report["torch"]["device"], "cpu")
        self.assertIn(report["torch"]["backend"], {"torch", "numpy"})


class RouterIsolationTests(unittest.TestCase):
    def test_training_rows_used_by_the_router_do_not_include_heldout_or_stress(self):
        train = _rows(ROOT / "data" / "train" / "train_v2.jsonl")
        held = _rows(ROOT / "data" / "heldout" / "heldout_v2.jsonl")
        stress = _rows(ROOT / "data" / "stress" / "stress.jsonl")
        banned = {(row["task"], str(row["input"]).strip().lower()) for row in held + stress}
        kept = [row for row in train if (row["task"], str(row["input"]).strip().lower()) not in banned]
        self.assertTrue(banned.isdisjoint((row["task"], str(row["input"]).strip().lower()) for row in kept))
        self.assertIn(("spelling-to-sound", "cat"), banned)
        self.assertIn(("spelling-to-sound", "read"), banned)

    def test_fit_path_does_not_read_the_heldout_or_stress_container(self):
        engine = Engine(ROOT / "data" / "stack")
        train = _rows(ROOT / "data" / "train" / "train_v2.jsonl")[:6]
        view = EvaluationView(_rows(ROOT / "data" / "heldout" / "heldout_v2.jsonl") + _rows(ROOT / "data" / "stress" / "stress.jsonl"))
        opened: list[str] = []
        real_open = Path.open
        real_read = Path.read_text

        def track_open(self, *args, **kwargs):
            opened.append(str(self))
            return real_open(self, *args, **kwargs)

        def track_read(self, *args, **kwargs):
            opened.append(str(self))
            return real_read(self, *args, **kwargs)

        Path.open = track_open  # type: ignore[method-assign]
        Path.read_text = track_read  # type: ignore[method-assign]
        try:
            matrix = HybridMatrix(engine)
            matrix.fit(train, view, v1_budget=0, reservoir_spec=SMALL_RESERVOIR)
        finally:
            Path.open = real_open  # type: ignore[method-assign]
            Path.read_text = real_read  # type: ignore[method-assign]
        self.assertEqual(view.fit_accesses, 0)
        for path in opened:
            lowered = path.replace("\\", "/").lower()
            self.assertNotIn("heldout_v2.jsonl", lowered)
            self.assertNotIn("heldout.jsonl", lowered)
            self.assertNotIn("stress.jsonl", lowered)
            self.assertNotIn("/heldout/", lowered)
            self.assertNotIn("/stress/", lowered)
        view.begin_fit()
        with self.assertRaises(RuntimeError):
            list(view)
        view.end_fit()

    def test_fitted_policy_is_invariant_when_heldout_and_stress_are_mutated(self):
        matrix = HybridMatrixTests.matrix
        view = HybridMatrixTests.view
        first = matrix.policy_bytes()
        self.assertEqual(view.fit_accesses, 0)
        originals = []
        for row in view.rows():
            originals.append((row, row.get("gold"), row.get("input")))
            row["gold"] = "MUTATED"
            row["input"] = "mutated-heldout-or-stress"
        try:
            matrix.fit_router(HybridMatrixTests.train, view)
            second = matrix.policy_bytes()
        finally:
            for row, gold, text in originals:
                row["gold"] = gold
                row["input"] = text
            matrix.fit_router(HybridMatrixTests.train, view)
        self.assertEqual(first, second)
        self.assertEqual(view.fit_accesses, 0)
        blob = matrix.policy_bytes().decode("utf-8")
        self.assertNotIn("mutated-heldout-or-stress", blob)
        self.assertNotIn("phone", blob)
        self.assertNotIn("happyness", blob)

    def test_policy_bytes_do_not_embed_heldout_or_stress_inputs(self):
        blob = HybridMatrixTests.matrix.policy_bytes().decode("utf-8")
        for row in HybridMatrixTests.heldout + HybridMatrixTests.stress:
            text = str(row["input"]).strip().lower()
            if len(text) < 4:
                continue
            self.assertNotIn(json.dumps(text), blob)


class FlagIdentityTests(unittest.TestCase):
    def test_flag_defaults_off_and_core_bytes_stay_identical(self):
        self.assertFalse(Settings().hybrid_matrix_enabled)
        self.assertFalse(Settings().neural_layer_enabled)
        for name in list(sys.modules):
            if name == "pslm.hybrid_matrix" or name.startswith("pslm.hybrid_matrix."):
                del sys.modules[name]
            if name == "pslm.neural" or name.startswith("pslm.neural."):
                del sys.modules[name]
        from pslm.api import answer

        engine = Engine(ROOT / "data" / "stack")
        via_engine = canonical(engine.answer("spelling-to-sound", "cat"))
        via_api = canonical(answer("spelling-to-sound", "cat"))
        self.assertEqual(via_engine, via_api)
        self.assertNotIn("pslm.hybrid_matrix", sys.modules)
        self.assertFalse(any(name.startswith("pslm.neural") for name in sys.modules))
        on = answer("spelling-to-sound", "cat", Settings(hybrid_matrix_enabled=True))
        self.assertEqual(via_api, canonical(on["core"]))
        self.assertEqual(on["output"], "K AE T")
        self.assertEqual(on["hybrid"]["mode"], "symbolic")
        self.assertFalse(on["hybrid"]["fitted"])
        self.assertFalse(any(name.startswith("pslm.neural") for name in sys.modules))

    def test_core_never_imports_the_matrix_or_neural_code(self):
        banned_roots = {"torch", "numpy", "np"}
        banned_modules = {"pslm.neural", "pslm.hal", "pslm.baselines", "pslm.settings", "pslm.hybrid_matrix", "pslm.reservoir"}
        for path in (ROOT / "pslm" / "core").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("hybrid_matrix", text)
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.split(".")[0], banned_roots, path.name)
                    self.assertFalse(any(name.startswith(mod) for mod in banned_modules), name)


if __name__ == "__main__":
    unittest.main()
