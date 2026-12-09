"""Contracts for the symbolic core, the neural flag, the HAL, and the logs."""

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

from pslm.core.engine import Engine  # noqa: E402
from pslm.core.knowledge import AppendLog  # noqa: E402
from pslm.core.trace import canonical  # noqa: E402
from pslm.hal.backend import detect_backend  # noqa: E402
from pslm.neural.registry import SUBSTRATES, get_substrate  # noqa: E402
from pslm.settings import Settings  # noqa: E402


class CoreTests(unittest.TestCase):
    def test_core_sources_do_not_import_neural_or_devices(self):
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

    def test_append_log_supersedes_without_deleting(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = AppendLog(Path(tmp) / "log.jsonl")
            log.append({"k": "cat", "v": "first"})
            before = (Path(tmp) / "log.jsonl").read_text(encoding="utf-8")
            log.append({"k": "cat", "v": "second"})
            after = (Path(tmp) / "log.jsonl").read_text(encoding="utf-8")
            self.assertTrue(after.startswith(before))
            self.assertEqual(len(after.splitlines()), 2)
            self.assertEqual(log.materialize()["cat"]["v"], "second")

    def test_answers_are_byte_identical(self):
        engine = Engine(ROOT / "data" / "stack")
        first = canonical(engine.answer("spelling-to-sound", "cat"))
        second = canonical(engine.answer("spelling-to-sound", "cat"))
        self.assertEqual(first, second)
        traced = engine.answer("spelling-to-sound", "cat")
        self.assertTrue(any(step["layer"] == "phoneme" for step in traced["trace"]))
        self.assertTrue(any(step["layer"] == "letter" for step in traced["trace"]))
        self.assertNotEqual(traced["output"], "unknown")

    def test_unknown_phrase_is_explicit(self):
        engine = Engine(ROOT / "data" / "stack")
        missing = engine.answer("phrasebook", "this phrase is not in the book")
        self.assertEqual(missing["status"], "unknown")
        self.assertEqual(missing["output"], "unknown")
        known = engine.answer("phrasebook", "thank you")
        self.assertEqual(known["status"], "ok")
        self.assertIn("gratitude", known["output"])

    def test_morphology_rule_trace(self):
        engine = Engine(ROOT / "data" / "stack")
        parsed = engine.answer("word-composition", "unhappy")
        self.assertEqual(parsed["output"], "un+happy")
        self.assertTrue(any(step["id"] == "morph:prefix:un" for step in parsed["trace"]))

    def test_definition_comes_from_the_stack(self):
        engine = Engine(ROOT / "data" / "stack")
        row = json.loads((ROOT / "data" / "stack" / "webster_top5k.jsonl").read_text(encoding="utf-8").splitlines()[0])
        defined = engine.answer("define", row["w"])
        self.assertEqual(defined["status"], "ok")
        self.assertEqual(defined["output"], row["g"])

    def test_stack_bytes_match_manifest(self):
        manifest = json.loads((ROOT / "data" / "stack" / "manifest.json").read_text(encoding="utf-8"))
        total = 0
        for name, meta in manifest["files"].items():
            path = ROOT / "data" / "stack" / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), meta["sha256"])
            total += path.stat().st_size
        self.assertEqual(total, manifest["stack_bytes"])
        self.assertLess(manifest["stack_bytes"], 10_000_000)

    def test_heldout_is_frozen_and_disjoint(self):
        held_path = ROOT / "data" / "heldout" / "heldout.jsonl"
        digest = hashlib.sha256(held_path.read_bytes()).hexdigest()
        self.assertEqual(digest, "7c5e5ceabe2aa215d84f094bddf65134a9c81a9452cfa444561f5e9d857843d2")
        self.assertEqual(digest, (ROOT / "data" / "heldout" / "heldout.sha256").read_text(encoding="utf-8").strip())
        held = [json.loads(line) for line in held_path.read_text(encoding="utf-8").splitlines() if line]
        train = [json.loads(line) for line in (ROOT / "data" / "train" / "train.jsonl").read_text(encoding="utf-8").splitlines() if line]
        held_inputs = {(row["task"], row["input"]) for row in held}
        train_inputs = {(row["task"], row["input"]) for row in train}
        self.assertTrue(held_inputs.isdisjoint(train_inputs))
        tasks = {row["task"] for row in held}
        self.assertEqual(tasks, {"spelling-to-sound", "word-composition", "phrasebook", "ontology"})
        rule_text = (ROOT / "pslm" / "core" / "phonemes.py").read_text(encoding="utf-8")
        for row in held:
            if row["task"] == "spelling-to-sound":
                self.assertNotIn(f'"{row["input"]}"', rule_text)

    def test_first_benchmark_row_is_preserved(self):
        rows = [
            json.loads(line)
            for line in (ROOT / "benchmarks" / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        first = rows[0]
        self.assertEqual(first["utc"], "2026-12-08T19:09:27Z")
        self.assertEqual(first["mode"], "symbolic")
        self.assertEqual(first["accuracy"], 0.875)
        self.assertEqual(first["learned_parameters"], 0)
        self.assertEqual(first["stack_bytes"], 1901993)
        self.assertEqual(first["hardware"]["device_tag"], "x86-cpu")


class FlagTests(unittest.TestCase):
    def test_flag_defaults_off_and_core_bytes_do_not_change(self):
        self.assertFalse(Settings().neural_layer_enabled)
        for name in list(sys.modules):
            if name == "pslm.neural" or name.startswith("pslm.neural."):
                del sys.modules[name]
        from pslm.api import answer

        off = answer("word-composition", "replay")
        self.assertFalse(any(name.startswith("pslm.neural") for name in sys.modules))
        on = answer("word-composition", "replay", Settings(neural_layer_enabled=True, substrate="time_neurons"))
        self.assertEqual(canonical(off), canonical(on["core"]))
        self.assertEqual(on["output"], off["output"])
        self.assertEqual(on["neural"]["substrate"], "time_neurons")

    def test_mlp_cannot_be_selected_as_a_substrate(self):
        self.assertNotIn("mlp", SUBSTRATES)
        with self.assertRaises(KeyError):
            get_substrate("mlp")

    def test_all_three_substrates_run(self):
        from pslm.api import answer

        core = answer("spelling-to-sound", "dog")
        for name in ("time_neurons", "continuum", "hyperfields"):
            wrapped = answer("spelling-to-sound", "dog", Settings(neural_layer_enabled=True, substrate=name))
            self.assertEqual(canonical(core), canonical(wrapped["core"]))
            self.assertGreater(wrapped["neural"]["learned_parameters"], 0)
            self.assertEqual(wrapped["neural"]["output"], core["output"])


class HalTests(unittest.TestCase):
    def test_missing_torch_falls_back(self):
        def boom():
            raise ImportError("torch missing")

        backend = detect_backend("auto", importer=boom)
        self.assertEqual(backend.name, "numpy")
        self.assertEqual(backend.device, "cpu")
        self.assertIsNotNone(backend.warning)

    def test_numpy_override_skips_torch(self):
        backend = detect_backend("numpy")
        self.assertEqual(backend.name, "numpy")

    def test_cuda_request_without_gpu_does_not_crash(self):
        backend = detect_backend("cuda")
        self.assertIn(backend.device, {"cpu", "cuda"})
        if backend.device == "cuda" and backend.detail == "rocm":
            self.assertTrue(backend.hip)


if __name__ == "__main__":
    unittest.main()
