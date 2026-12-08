"""Self-supervised fitting stays off the witness set and off the frozen core."""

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
from pslm.selfsup.corpus import (  # noqa: E402
    Corpus,
    WitnessView,
    build_samples,
    input_sha,
    load_excluded,
    make_sample,
    split_reserve,
)
from pslm.selfsup.fit import fit_stream, positions_of, unambiguous_probe  # noqa: E402
from pslm.selfsup.residual import magnitude, signed_residual  # noqa: E402
from pslm.selfsup.session import fit_corpus  # noqa: E402
from pslm.settings import Settings  # noqa: E402


class ResidualTests(unittest.TestCase):
    def test_signed_residual_is_zero_only_on_a_hit(self):
        self.assertEqual(signed_residual("x", "x"), 0)
        self.assertEqual(signed_residual(None, "x"), 1)
        self.assertEqual(signed_residual("b", "a"), 1)
        self.assertEqual(signed_residual("a", "b"), -1)
        self.assertEqual(magnitude(signed_residual("a", "b")), 1)
        self.assertGreaterEqual(magnitude(signed_residual("a", "b")), 0)

    def test_accepted_change_strictly_decreases_a_non_negative_residual(self):
        stream = [(("letters", "", "a"), "x")] * 3 + [(("letters", "", "a"), "y")]
        result = fit_stream(stream, unambiguous_probe(stream), budget=10, max_epochs=4)
        after = [row["residual_after"] for row in result.audit]
        before = [row["residual_before"] for row in result.audit]
        self.assertTrue(after)
        self.assertTrue(all(value >= 0 for value in after))
        self.assertTrue(all(value >= 0 for value in before))
        self.assertTrue(all(left > right for left, right in zip(before, after)))
        self.assertEqual(result.learned_float_parameters, 0)
        self.assertEqual(result.halt, "fixed_point")
        self.assertNotIn(".", json.dumps(result.train_residual_per_epoch))

    def test_budget_zero_stops_without_a_negative_residual(self):
        stream = [(("letters", "", "a"), "x")]
        result = fit_stream(stream, [], budget=0, max_epochs=2)
        self.assertEqual(result.halt, "budget_exhausted")
        self.assertEqual(result.accepted, 0)
        self.assertTrue(all(value >= 0 for value in result.train_residual_per_epoch))


class WitnessTests(unittest.TestCase):
    def _corpus(self) -> Corpus:
        rows = [make_sample("letters", f"w{index}", tuple(f"w{index}") + ("$",)) for index in range(40)]
        banned = {input_sha("held"), input_sha("stress")}
        rows.append(make_sample("letters", "held", ("h", "e", "l", "d", "$")))
        rows.append(make_sample("spelling-to-sound", "stress", ("s", "t", "$")))
        kept = [row for row in rows if row.input_sha not in banned]
        training, reserve = split_reserve(kept, seed=0)
        corpus = Corpus(training, reserve)
        corpus.bind_exclusions(banned)
        return corpus

    def test_training_stream_sha_does_not_meet_witness_heldout_or_stress(self):
        corpus = self._corpus()
        witnesses = corpus.draw_witnesses(0, count=5)
        train = corpus.training_stream()
        train_sha = {sample.sha for sample in train}
        train_input = {sample.input_sha for sample in train}
        self.assertTrue(train_sha.isdisjoint({sample.sha for sample in witnesses}))
        self.assertNotIn(input_sha("held"), train_input)
        self.assertNotIn(input_sha("stress"), train_input)
        self.assertTrue(all(sample.input_sha not in {input_sha("held"), input_sha("stress")} for sample in witnesses))

    def test_fit_path_does_not_read_the_witness_container(self):
        corpus = self._corpus()
        corpus.draw_witnesses(0, count=5)
        result = fit_corpus(corpus, budget=100, max_epochs=3)
        self.assertEqual(corpus.witnesses.fit_accesses, 0)
        self.assertGreaterEqual(result.accepted, 0)
        corpus.begin_fit()
        with self.assertRaises(RuntimeError):
            list(corpus.witnesses)
        corpus.end_fit()

    def test_fitted_table_is_invariant_when_witnesses_are_mutated(self):
        corpus = self._corpus()
        corpus.draw_witnesses(0, count=5)
        first = fit_corpus(corpus, budget=100, max_epochs=3).canonical_bytes()
        mutated = make_sample("letters", "mutated-witness", ("nope", "$"))
        corpus.witnesses = WitnessView((mutated,) * 5)
        second = fit_corpus(corpus, budget=100, max_epochs=3).canonical_bytes()
        self.assertEqual(first, second)

    def test_retired_witnesses_stay_out_of_later_training_streams(self):
        corpus = self._corpus()
        first = corpus.draw_witnesses(0, count=5)
        corpus.training = corpus.training + first
        later = {sample.sha for sample in corpus.training_stream()}
        self.assertTrue({sample.sha for sample in first}.isdisjoint(later))
        corpus.draw_witnesses(1, count=5)
        again = {sample.sha for sample in corpus.training_stream()}
        self.assertTrue({sample.sha for sample in first}.isdisjoint(again))


class CoreIsolationTests(unittest.TestCase):
    def test_selfsup_sources_are_stdlib_and_not_imported_by_the_core(self):
        banned = {"numpy", "torch", "np"}
        for path in (ROOT / "pslm" / "selfsup").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.split(".")[0], banned, path.name)
        for path in (ROOT / "pslm" / "core").rglob("*.py"):
            self.assertNotIn("selfsup", path.read_text(encoding="utf-8"))
            self.assertNotIn("self_supervised", path.read_text(encoding="utf-8"))

    def test_flag_defaults_off_and_core_bytes_stay_identical(self):
        self.assertFalse(Settings().self_supervised_enabled)
        self.assertFalse(Settings().neural_layer_enabled)
        for name in list(sys.modules):
            if name == "pslm.selfsup.runtime" or name.startswith("pslm.selfsup.runtime."):
                del sys.modules[name]
        from pslm.api import answer

        engine = Engine(ROOT / "data" / "stack")
        via_engine = canonical(engine.answer("spelling-to-sound", "cat"))
        via_api = canonical(answer("spelling-to-sound", "cat"))
        self.assertEqual(via_engine, via_api)
        self.assertNotIn("pslm.selfsup.runtime", sys.modules)

    def test_stack_corpus_drops_heldout_and_stress_inputs(self):
        banned = load_excluded(ROOT)
        self.assertIn(input_sha("cat"), banned)
        self.assertIn(input_sha("read"), banned)
        self.assertIn(input_sha("good morning"), banned)
        samples = build_samples(ROOT, banned)
        inputs = {sample.input_sha for sample in samples}
        self.assertTrue(banned.isdisjoint(inputs))
        positions = []
        for sample in samples[:20]:
            positions.extend(positions_of(sample.task, sample.symbols))
        self.assertTrue(positions)


if __name__ == "__main__":
    unittest.main()
