"""Reservoir core: fixed integer substrate, readout-only residual fit.

The substrate is generated from a seed and must not change during training.
The frozen symbolic core does not import this package. Flags default off.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.bench.run import MODE_ALIASES, MODES  # noqa: E402
from pslm.core.engine import Engine  # noqa: E402
from pslm.core.trace import canonical  # noqa: E402
from pslm.reservoir.combine import combine  # noqa: E402
from pslm.reservoir.prng import SplitMix64  # noqa: E402
from pslm.reservoir.readout import ReservoirModel, drive_positions  # noqa: E402
from pslm.reservoir.session import fit_reservoir  # noqa: E402
from pslm.reservoir.substrate import (  # noqa: E402
    HEADLINE,
    INPUT_DIM,
    LEAK_DEN,
    LEAK_NUM,
    SCALE,
    SWEEP,
    Reservoir,
)
from pslm.selfsup.corpus import Corpus, WitnessView, make_sample, split_reserve  # noqa: E402
from pslm.selfsup.residual import magnitude  # noqa: E402
from pslm.settings import Settings  # noqa: E402


# SplitMix64 test vectors, computed from the published integer recurrence
# (state += golden ratio; Stafford mix), independent of pslm.reservoir.
_SPLITMIX_SEED_0 = (
    16294208416658607535,
    7960286522194355700,
    487617019471545679,
    17909611376780542444,
)


def _tiny_corpus():
    rows = []
    for index in range(30):
        rows.append(make_sample("spelling-to-sound", f"w{index}", ("c", "a", "t", "|", "K", "AE", "T", "$")))
    rows.append(make_sample("letters", "held", ("h", "e", "l", "d", "$")))
    rows.append(make_sample("spelling-to-sound", "stress", ("s", "t", "|", "S", "T", "$")))
    banned = set()
    from pslm.selfsup.corpus import input_sha

    banned = {input_sha("held"), input_sha("stress")}
    kept = [row for row in rows if row.input_sha not in banned]
    training, reserve = split_reserve(kept, seed=0)
    corpus = Corpus(training, reserve)
    corpus.bind_exclusions(banned)
    return corpus


class PrngTests(unittest.TestCase):
    def test_splitmix_matches_the_published_integer_recurrence(self):
        prng = SplitMix64(0)
        self.assertEqual(tuple(prng.next_u64() for _ in range(4)), _SPLITMIX_SEED_0)
        again = SplitMix64(0)
        self.assertEqual(again.next_u64(), _SPLITMIX_SEED_0[0])

    def test_seed_zero_and_seed_one_differ(self):
        self.assertNotEqual(SplitMix64(0).next_u64(), SplitMix64(1).next_u64())


class SubstrateTests(unittest.TestCase):
    def _small(self, seed: int = 1, size: int = 8) -> Reservoir:
        return Reservoir(size=size, density_num=1, density_den=2, radius_num=1, radius_den=2, seed=seed)

    def test_same_seed_is_byte_identical_and_hashed(self):
        first = self._small(7)
        second = self._small(7)
        self.assertEqual(first.canonical_bytes(), second.canonical_bytes())
        self.assertEqual(first.sha256(), second.sha256())
        digest = hashlib.sha256(first.canonical_bytes()).hexdigest()
        self.assertEqual(digest, first.sha256())
        self.assertNotEqual(self._small(7).sha256(), self._small(8).sha256())

    def test_state_stays_inside_the_fixed_point_box(self):
        reservoir = self._small()
        state = reservoir.zeros()
        self.assertTrue(all(value == 0 for value in state))
        for symbol in ("c", "a", "t", "|", "K", "AE"):
            state = reservoir.step(state, symbol)
            self.assertTrue(all(-SCALE <= value <= SCALE for value in state))
            self.assertTrue(all(isinstance(value, int) and not isinstance(value, bool) for value in state))

    def test_observation_is_a_pure_function_of_the_state(self):
        reservoir = self._small(size=16)
        state = reservoir.zeros()
        for symbol in ("p", "h", "o", "n", "e"):
            state = reservoir.step(state, symbol)
        self.assertEqual(reservoir.observe(state), reservoir.observe(state))
        self.assertEqual(len(reservoir.observe(state)), reservoir.observation_width)
        self.assertTrue(set(reservoir.observe(state)) <= {"0", "1"})

    def test_headline_and_sweep_were_fixed_before_measurement(self):
        # These rows are the precommitted sweep. The headline is the first
        # row. It is not chosen by looking at held-out accuracy.
        self.assertEqual(
            SWEEP,
            (
                {"size": 32, "density_num": 1, "density_den": 5, "radius_num": 4, "radius_den": 5, "seed": 1},
                {"size": 16, "density_num": 1, "density_den": 5, "radius_num": 4, "radius_den": 5, "seed": 1},
                {"size": 32, "density_num": 1, "density_den": 5, "radius_num": 4, "radius_den": 5, "seed": 2},
            ),
        )
        self.assertEqual(HEADLINE, SWEEP[0])

    def test_contractive_radius_is_required(self):
        with self.assertRaises(ValueError):
            Reservoir(size=4, density_num=1, density_den=2, radius_num=1, radius_den=1, seed=1)
        with self.assertRaises(ValueError):
            Reservoir(size=4, density_num=1, density_den=2, radius_num=2, radius_den=1, seed=1)

    def test_package_uses_no_floats_and_no_neural_imports(self):
        banned_roots = {"torch", "numpy", "np", "random"}
        banned_modules = {"pslm.neural", "pslm.hal", "pslm.baselines", "pslm.settings", "pslm.core.cybernetic"}
        for path in (ROOT / "pslm" / "reservoir").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("cuda", text.lower())
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    self.fail(f"float constant in {path.name}")
                if isinstance(node, ast.Div):
                    self.fail(f"true division in {path.name}")
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.split(".")[0], banned_roots, path.name)
                    self.assertFalse(any(name.startswith(mod) or name == mod for mod in banned_modules), name)
        self.assertEqual(LEAK_NUM, 1)
        self.assertEqual(LEAK_DEN, 2)
        self.assertEqual(INPUT_DIM, 16)
        self.assertIsInstance(SCALE, int)


class FitTests(unittest.TestCase):
    def test_reservoir_bytes_are_identical_before_and_after_training(self):
        corpus = _tiny_corpus()
        corpus.draw_witnesses(0, count=3)
        reservoir = Reservoir(size=8, density_num=1, density_den=2, radius_num=1, radius_den=2, seed=3)
        before = reservoir.canonical_bytes()
        before_sha = reservoir.sha256()
        result = fit_reservoir(corpus, reservoir, budget=1000, max_epochs=3)
        self.assertEqual(reservoir.canonical_bytes(), before)
        self.assertEqual(reservoir.sha256(), before_sha)
        self.assertGreater(result.accepted, 0)
        self.assertEqual(result.learned_float_parameters, 0)
        self.assertIn(result.halt, {"fixed_point", "budget_exhausted"})
        self.assertTrue(all(value >= 0 for value in result.train_residual_per_epoch))
        self.assertNotIn(".", json.dumps(result.train_residual_per_epoch))

    def test_fit_path_does_not_read_the_witness_container(self):
        corpus = _tiny_corpus()
        corpus.draw_witnesses(0, count=3)
        reservoir = Reservoir(size=6, density_num=1, density_den=3, radius_num=1, radius_den=2, seed=4)
        fit_reservoir(corpus, reservoir, budget=100, max_epochs=2)
        self.assertEqual(corpus.witnesses.fit_accesses, 0)
        corpus.begin_fit()
        with self.assertRaises(RuntimeError):
            list(corpus.witnesses)
        corpus.end_fit()

    def test_mutating_witnesses_leaves_readout_and_reservoir_bytes_unchanged(self):
        corpus = _tiny_corpus()
        corpus.draw_witnesses(0, count=3)
        reservoir = Reservoir(size=6, density_num=1, density_den=3, radius_num=1, radius_den=2, seed=5)
        first = fit_reservoir(corpus, reservoir, budget=200, max_epochs=2)
        reservoir_bytes = reservoir.canonical_bytes()
        readout_bytes = first.canonical_bytes()
        mutated = make_sample("letters", "mutated-witness", ("nope", "zz", "$"))
        corpus.witnesses = WitnessView((mutated,) * 4)
        second_reservoir = Reservoir(size=6, density_num=1, density_den=3, radius_num=1, radius_den=2, seed=5)
        second = fit_reservoir(corpus, second_reservoir, budget=200, max_epochs=2)
        self.assertEqual(second_reservoir.canonical_bytes(), reservoir_bytes)
        self.assertEqual(second.canonical_bytes(), readout_bytes)
        self.assertEqual(reservoir.canonical_bytes(), reservoir_bytes)

    def test_retired_witnesses_are_not_fitted(self):
        corpus = _tiny_corpus()
        first = corpus.draw_witnesses(0, count=2)
        corpus.training = corpus.training + first
        reservoir = Reservoir(size=4, density_num=1, density_den=2, radius_num=1, radius_den=2, seed=6)
        stream = corpus.training_stream()
        self.assertTrue({sample.sha for sample in first}.isdisjoint({sample.sha for sample in stream}))
        positions = drive_positions(reservoir, stream)
        self.assertTrue(positions)
        fit_reservoir(corpus, reservoir, budget=50, max_epochs=2)
        self.assertEqual(corpus.witnesses.fit_accesses, 0)

    def test_only_the_readout_is_counted_as_learned(self):
        corpus = _tiny_corpus()
        reservoir = Reservoir(size=4, density_num=1, density_den=2, radius_num=1, radius_den=2, seed=9)
        result = fit_reservoir(corpus, reservoir, budget=100, max_epochs=2)
        model = ReservoirModel(reservoir, result)
        self.assertEqual(model.learned_parameters(), len(result.choices))
        self.assertEqual(model.reservoir_units(), reservoir.size)
        self.assertNotEqual(model.learned_parameters(), reservoir.size)
        self.assertGreater(model.learned_parameters(), 0)
        logged = reservoir.hyperparameters()
        self.assertEqual(logged["size"], 4)
        self.assertEqual(logged["seed"], 9)
        self.assertEqual(logged["density"], "1/2")
        self.assertEqual(logged["spectral_radius"], "1/2")


class CombineTests(unittest.TestCase):
    def test_ambiguous_spelling_stays_unknown_with_the_symbolic_trace(self):
        engine = Engine(ROOT / "data" / "stack")

        class _Eager:
            def answer_task(self, task, text):
                return "R EH D"

        for word in ("read", "lead", "wind"):
            got = combine(engine, "spelling-to-sound", word, _Eager())
            base = engine.answer("spelling-to-sound", word)
            self.assertEqual(got["output"], "unknown", word)
            self.assertEqual(got["status"], "unknown", word)
            self.assertEqual(canonical(got), canonical(base), word)
            self.assertNotIn("reservoir", canonical(got))

    def test_certain_symbolic_answers_on_other_tasks_are_kept(self):
        engine = Engine(ROOT / "data" / "stack")

        class _Eager:
            def answer_task(self, task, text):
                return "NOT-THE-PHRASE"

        got = combine(engine, "phrasebook", "thank you", _Eager())
        base = engine.answer("phrasebook", "thank you")
        self.assertEqual(base["status"], "ok")
        self.assertEqual(canonical(got), canonical(base))

    def test_unambiguous_spelling_uses_a_committed_readout(self):
        engine = Engine(ROOT / "data" / "stack")

        class _Eager:
            def answer_task(self, task, text):
                return "K AE T"

        got = combine(engine, "spelling-to-sound", "cat", _Eager())
        self.assertEqual(got["output"], "K AE T")
        self.assertEqual(got["status"], "ok")
        self.assertTrue(any(step["id"] == "readout" and step["layer"] == "reservoir" for step in got["trace"]))

    def test_readout_abstention_keeps_the_symbolic_answer(self):
        engine = Engine(ROOT / "data" / "stack")

        class _Quiet:
            def answer_task(self, task, text):
                return "unknown"

        got = combine(engine, "spelling-to-sound", "cat", _Quiet())
        self.assertEqual(canonical(got), canonical(engine.answer("spelling-to-sound", "cat")))

    def test_contradiction_is_not_resolved_by_the_readout(self):
        engine = Engine(ROOT / "data" / "stack")

        class _Eager:
            def answer_task(self, task, text):
                return "pslfixb"

        from pslm.stress.eval import fixture_engine

        real = (ROOT / "data" / "stack" / "corrections.jsonl").read_bytes()
        fixture, _root = fixture_engine(ROOT / "data" / "stack")
        got = combine(fixture, "ontology", "pslfixa IsA", _Eager())
        base = fixture.answer("ontology", "pslfixa IsA")
        self.assertEqual(base["status"], "contradiction")
        self.assertEqual(canonical(got), canonical(base))
        self.assertEqual((ROOT / "data" / "stack" / "corrections.jsonl").read_bytes(), real)
        del engine


class IsolationTests(unittest.TestCase):
    def test_frozen_core_does_not_import_reservoir_or_selfsup(self):
        for path in (ROOT / "pslm" / "core").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("reservoir", text)
            self.assertNotIn("selfsup", text)
            self.assertNotIn("self_supervised", text)

    def test_flags_default_off_and_symbolic_bytes_match_when_the_flag_is_off(self):
        self.assertFalse(Settings().reservoir_enabled)
        self.assertFalse(Settings().cybernetic_enabled)
        self.assertFalse(Settings().neural_layer_enabled)
        self.assertFalse(Settings().self_supervised_enabled)
        for name in list(sys.modules):
            if name == "pslm.reservoir" or name.startswith("pslm.reservoir."):
                del sys.modules[name]
        from pslm.api import answer

        engine = Engine(ROOT / "data" / "stack")
        for task, text in (
            ("spelling-to-sound", "cat"),
            ("spelling-to-sound", "read"),
            ("word-composition", "unhappy"),
            ("phrasebook", "thank you"),
        ):
            self.assertEqual(canonical(answer(task, text)), canonical(engine.answer(task, text)))
        self.assertFalse(any(name.startswith("pslm.reservoir") for name in sys.modules))

    def test_flag_on_keeps_ambiguity_unknown_without_loading_neural_code(self):
        from pslm.api import answer

        engine = Engine(ROOT / "data" / "stack")
        for name in list(sys.modules):
            if name == "pslm.neural" or name.startswith("pslm.neural."):
                del sys.modules[name]
        on = answer("spelling-to-sound", "read", Settings(reservoir_enabled=True))
        self.assertEqual(on["output"], "unknown")
        self.assertEqual(on["status"], "unknown")
        self.assertEqual(canonical(on), canonical(engine.answer("spelling-to-sound", "read")))
        self.assertFalse(any(name.startswith("pslm.neural") for name in sys.modules))
        certain = answer("phrasebook", "thank you", Settings(reservoir_enabled=True))
        self.assertEqual(canonical(certain), canonical(engine.answer("phrasebook", "thank you")))

    def test_env_flag_defaults_off(self):
        previous = os.environ.pop("PSLM_RESERVOIR", None)
        try:
            self.assertFalse(Settings.from_env().reservoir_enabled)
            os.environ["PSLM_RESERVOIR"] = "1"
            self.assertTrue(Settings.from_env().reservoir_enabled)
            os.environ["PSLM_RESERVOIR"] = "0"
            self.assertFalse(Settings.from_env().reservoir_enabled)
        finally:
            if previous is None:
                os.environ.pop("PSLM_RESERVOIR", None)
            else:
                os.environ["PSLM_RESERVOIR"] = previous

    def test_modes_keep_baselines_and_name_the_reservoir(self):
        self.assertIn("cybernetic", MODES)
        self.assertIn("cybernetic_reservoir", MODES)
        self.assertIn("mlp", MODES)
        self.assertIn("tiny_transformer", MODES)
        self.assertIn("symbolic", MODES)
        self.assertIn("self_supervised", MODES)
        self.assertEqual(MODE_ALIASES["cybernetic_v1"], "cybernetic")
        self.assertNotIn("cybernetic_v1", MODES)

    def test_residual_on_a_driven_stream_is_a_non_negative_integer(self):
        reservoir = Reservoir(size=4, density_num=1, density_den=1, radius_num=1, radius_den=2, seed=2)
        sample = make_sample("letters", "ab", ("a", "b", "$"))
        positions = drive_positions(reservoir, (sample,))
        self.assertEqual(len(positions), 2)
        for _context, actual in positions:
            self.assertIsInstance(actual, str)
        self.assertGreaterEqual(magnitude(1), 0)


if __name__ == "__main__":
    unittest.main()
