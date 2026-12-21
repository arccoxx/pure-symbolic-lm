"""Reservoir core: frozen random substrate, trained readout only.

The substrate is an integer echo-state map. Its bytes are fixed by the
hyperparameters and a deterministic PRNG. Readout fitting reuses the
self-supervised residual loop and must not read the witness set.
"""

from __future__ import annotations

import ast
import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.bench.run import MODES  # noqa: E402
from pslm.core.engine import Engine  # noqa: E402
from pslm.core.trace import canonical  # noqa: E402
from pslm.reservoir.prng import XorShift64Star  # noqa: E402
from pslm.reservoir.readout import drive_positions, fit_readout  # noqa: E402
from pslm.reservoir.spec import (  # noqa: E402
    ALIAS_OF,
    COMMON,
    SWEEP,
    make_spec,
    mode_spec,
)
from pslm.reservoir.substrate import Reservoir, div_trunc, scale_down  # noqa: E402
from pslm.selfsup.corpus import Corpus, WitnessView, make_sample, split_reserve  # noqa: E402
from pslm.selfsup.residual import magnitude, signed_residual  # noqa: E402
from pslm.settings import Settings  # noqa: E402


# Frozen outputs of the documented xorshift64* recurrence. Seed 1, then the
# zero-seed constant. These lock the PRNG; they are not fitted.
_SEED1 = (
    5180492295206395165,
    12380297144915551517,
    13389498078930870103,
    5599127315341312413,
)
_SEED0 = (
    973819730272012410,
    6108091081255984487,
    12125365036566318712,
    9038174178950858617,
)


def _toy_spec(**overrides):
    base = dict(
        size=8,
        density_millis=250,
        seed=1,
        leak_num=1,
        leak_den=2,
        gain_shift=2,
        code_bits=4,
        clip=15,
        input_gain=4,
    )
    base.update(overrides)
    return make_spec_raw(base)


def make_spec_raw(fields: dict):
    from pslm.reservoir.substrate import ReservoirSpec

    return ReservoirSpec(**fields)


def _corpus() -> Corpus:
    rows = []
    for index in range(30):
        word = f"w{index}"
        letters = tuple(word) + ("|", "K", "AE", "$")
        rows.append(make_sample("spelling-to-sound", word, letters))
    training, reserve = split_reserve(rows, seed=0)
    corpus = Corpus(training, reserve)
    corpus.draw_witnesses(0, count=4)
    return corpus


class PrngTests(unittest.TestCase):
    def test_xorshift64star_matches_the_frozen_vectors(self):
        one = XorShift64Star(1)
        self.assertEqual(tuple(one.next_u64() for _ in range(4)), _SEED1)
        zero = XorShift64Star(0)
        self.assertEqual(tuple(zero.next_u64() for _ in range(4)), _SEED0)
        again = XorShift64Star(1)
        self.assertEqual(again.next_u64(), _SEED1[0])

    def test_integer_scaling_truncates_toward_zero(self):
        self.assertEqual(scale_down(5, 2), 1)
        self.assertEqual(scale_down(-5, 2), -1)
        self.assertEqual(div_trunc(3, 2), 1)
        self.assertEqual(div_trunc(-3, 2), -1)
        self.assertIsInstance(scale_down(-5, 2), int)


class SubstrateTests(unittest.TestCase):
    def test_same_spec_is_byte_identical_and_another_seed_is_not(self):
        spec = _toy_spec()
        first = Reservoir.generate(spec)
        second = Reservoir.generate(spec)
        self.assertEqual(first.substrate_bytes(), second.substrate_bytes())
        self.assertTrue(first.substrate_bytes().startswith(b"RSR1"))
        self.assertEqual(first.sha256(), hashlib.sha256(first.substrate_bytes()).hexdigest())
        other = Reservoir.generate(_toy_spec(seed=2))
        self.assertNotEqual(first.substrate_bytes(), other.substrate_bytes())

    def test_weights_are_integers_inside_the_clip_and_stepping_does_not_edit_them(self):
        reservoir = Reservoir.generate(_toy_spec())
        before = reservoir.substrate_bytes()
        state = reservoir.zeros()
        self.assertTrue(all(value == 0 for value in state))
        seen = set()
        for symbol in ("a", "b", "c", "d", "e"):
            state = reservoir.step(state, symbol)
            seen.update(state)
            for value in state:
                self.assertIsInstance(value, int)
                self.assertGreaterEqual(value, -reservoir.spec.clip)
                self.assertLessEqual(value, reservoir.spec.clip)
        self.assertTrue(any(value != 0 for value in seen))
        self.assertEqual(reservoir.substrate_bytes(), before)
        self.assertEqual(reservoir.learned_parameters(), 0)
        self.assertGreater(reservoir.fixed_weight_count(), 0)
        self.assertNotEqual(reservoir.step(reservoir.zeros(), "a"), reservoir.step(reservoir.zeros(), "b"))

    def test_hyperparameters_are_logged_and_the_primary_sweep_is_precommitted(self):
        spec = make_spec(48, 0)
        logged = spec.as_dict()
        for key in (
            "size",
            "density_millis",
            "seed",
            "leak_num",
            "leak_den",
            "gain_shift",
            "code_bits",
            "clip",
            "input_gain",
            "degree",
            "spectral_radius_num",
            "spectral_radius_den",
        ):
            self.assertIn(key, logged)
            self.assertIsInstance(logged[key], int)
        self.assertLess(logged["spectral_radius_num"], logged["spectral_radius_den"])
        self.assertEqual(logged["spectral_radius_den"], 1 << logged["gain_shift"])
        self.assertEqual(
            SWEEP,
            (
                ("cybernetic_reservoir", 48, 0),
                ("cybernetic_reservoir_n32_s0", 32, 0),
                ("cybernetic_reservoir_n48_s1", 48, 1),
                ("cybernetic_reservoir_n64_s2", 64, 2),
            ),
        )
        self.assertEqual(COMMON["density_millis"], 100)
        self.assertEqual(COMMON["gain_shift"], 3)
        self.assertEqual(ALIAS_OF["cybernetic"], "cybernetic_reservoir")
        self.assertEqual(mode_spec("cybernetic").as_dict(), mode_spec("cybernetic_reservoir").as_dict())
        self.assertIsNone(mode_spec("cybernetic_v1"))
        for name, size, seed in SWEEP:
            resolved = mode_spec(name)
            self.assertEqual(resolved.size, size)
            self.assertEqual(resolved.seed, seed)
            self.assertLess(resolved.spectral_radius_num(), resolved.spectral_radius_den())

    def test_a_spec_that_is_not_contractive_is_refused(self):
        with self.assertRaises(ValueError):
            _toy_spec(size=32, density_millis=1000, gain_shift=0)


class ReadoutAndWitnessTests(unittest.TestCase):
    def test_training_does_not_change_reservoir_bytes(self):
        corpus = _corpus()
        reservoir = Reservoir.generate(_toy_spec())
        before = reservoir.substrate_bytes()
        before_sha = reservoir.sha256()
        model = fit_readout(corpus, reservoir, budget=1000, max_epochs=3)
        self.assertEqual(reservoir.substrate_bytes(), before)
        self.assertEqual(reservoir.sha256(), before_sha)
        self.assertEqual(model.reservoir.sha256(), before_sha)
        self.assertEqual(corpus.witnesses.fit_accesses, 0)
        self.assertGreater(model.learned_parameters(), 0)
        self.assertEqual(model.result.learned_float_parameters, 0)
        self.assertEqual(reservoir.learned_parameters(), 0)
        self.assertTrue(model.readout_bytes())
        self.assertNotEqual(model.readout_bytes(), before)

    def test_witness_reads_during_fit_raise_and_mutation_does_not_change_the_readout(self):
        corpus = _corpus()
        reservoir = Reservoir.generate(_toy_spec())
        first = fit_readout(corpus, reservoir, budget=1000, max_epochs=3)
        self.assertEqual(corpus.witnesses.fit_accesses, 0)
        corpus.begin_fit()
        with self.assertRaises(RuntimeError):
            list(corpus.witnesses)
        corpus.end_fit()
        mutated = WitnessView((make_sample("spelling-to-sound", "mutated", ("z", "|", "ZZ", "$")),) * 3)
        corpus.witnesses = mutated
        other = Reservoir.generate(_toy_spec())
        self.assertEqual(other.substrate_bytes(), reservoir.substrate_bytes())
        second = fit_readout(corpus, other, budget=1000, max_epochs=3)
        self.assertEqual(first.readout_bytes(), second.readout_bytes())
        self.assertEqual(reservoir.substrate_bytes(), other.substrate_bytes())

    def test_accepted_readout_edits_strictly_decrease_a_non_negative_residual(self):
        corpus = _corpus()
        model = fit_readout(corpus, Reservoir.generate(_toy_spec()), budget=1000, max_epochs=3)
        self.assertTrue(model.result.audit)
        for row in model.result.audit:
            self.assertGreaterEqual(row["residual_before"], 0)
            self.assertGreaterEqual(row["residual_after"], 0)
            self.assertLess(row["residual_after"], row["residual_before"])
            self.assertEqual(magnitude(signed_residual("nope", "yep")), 1)
        self.assertNotIn(".", "".join(str(value) for value in model.result.train_residual_per_epoch))
        self.assertIn(model.result.halt, {"fixed_point", "budget_exhausted"})

    def test_zero_budget_fits_nothing_and_leaves_the_reservoir_bytes(self):
        corpus = _corpus()
        reservoir = Reservoir.generate(_toy_spec())
        before = reservoir.substrate_bytes()
        model = fit_readout(corpus, reservoir, budget=0, max_epochs=2)
        self.assertEqual(model.result.halt, "budget_exhausted")
        self.assertEqual(model.result.accepted, 0)
        self.assertEqual(model.learned_parameters(), 0)
        self.assertEqual(reservoir.substrate_bytes(), before)

    def test_retired_witnesses_do_not_enter_the_readout(self):
        corpus = _corpus()
        retired = corpus.witnesses.snapshot()
        corpus.training = corpus.training + retired
        reservoir = Reservoir.generate(_toy_spec())
        touched = fit_readout(corpus, reservoir, budget=1000, max_epochs=3).readout_bytes()
        clean_rows = [sample for sample in corpus.training if sample.sha not in {item.sha for item in retired}]
        clean = Corpus(tuple(clean_rows), corpus.reserve, list(corpus.ledger))
        clean.draw_witnesses = lambda *args, **kwargs: None  # type: ignore[method-assign]
        # The ledger already records the retired shas. A fresh view is not required.
        clean.witnesses = WitnessView(())
        other = fit_readout(clean, Reservoir.generate(_toy_spec()), budget=1000, max_epochs=3).readout_bytes()
        self.assertEqual(touched, other)

    def test_drive_positions_are_deterministic_and_do_not_use_floats(self):
        reservoir = Reservoir.generate(_toy_spec())
        symbols = ("c", "a", "t", "|", "K", "$")
        first = drive_positions(reservoir, "spelling-to-sound", symbols)
        second = drive_positions(Reservoir.generate(_toy_spec()), "spelling-to-sound", symbols)
        self.assertEqual(first, second)
        self.assertTrue(first)
        for (_context, actual), (_again, _actual) in zip(first, second):
            self.assertIsInstance(actual, str)


class CombinationTests(unittest.TestCase):
    def test_ambiguous_input_stays_unknown_with_its_trace(self):
        from pslm.reservoir.combine import combine_answer

        engine = Engine(ROOT / "data" / "stack")
        for word in ("read", "lead", "wind"):
            symbolic = engine.answer("spelling-to-sound", word)
            combined = combine_answer(symbolic, "spelling-to-sound", word, "K AE T", homograph=True)
            self.assertEqual(combined["output"], "unknown", word)
            self.assertEqual(combined["status"], "unknown", word)
            blob = " ".join(step["detail"] for step in combined["trace"])
            self.assertGreaterEqual(blob.count(" "), 1)
            self.assertEqual(canonical(symbolic), canonical(engine.answer("spelling-to-sound", word)))
            for reading in engine.homographs[word]:
                self.assertIn(reading, blob, word)

    def test_contradiction_is_not_overridden(self):
        from pslm.reservoir.combine import combine_answer

        symbolic = {
            "input": "pslfixa IsA",
            "output": "unknown",
            "status": "contradiction",
            "task": "ontology",
            "trace": [{"detail": "both", "id": "edge", "layer": "ontology"}],
        }
        combined = combine_answer(symbolic, "ontology", "pslfixa IsA", "guess", homograph=False)
        self.assertEqual(combined["status"], "contradiction")
        self.assertEqual(combined["output"], "unknown")
        self.assertEqual(combined["trace"], symbolic["trace"])

    def test_readout_is_used_for_spelling_and_symbolic_stands_elsewhere(self):
        from pslm.reservoir.combine import combine_answer

        certain = {
            "input": "cat",
            "output": "K AE T",
            "status": "ok",
            "task": "spelling-to-sound",
            "trace": [
                {"detail": "letter:c", "id": "letter:0", "layer": "letter"},
                {"detail": "[C]=/K/", "id": "nrl:C:11", "layer": "phoneme"},
            ],
        }
        replaced = combine_answer(certain, "spelling-to-sound", "cat", "K AE D", homograph=False)
        self.assertEqual(replaced["output"], "K AE D")
        self.assertEqual(replaced["status"], "ok")
        self.assertTrue(any(step["layer"] == "letter" for step in replaced["trace"]))
        self.assertTrue(any(step["layer"] == "reservoir" for step in replaced["trace"]))
        self.assertEqual(certain["output"], "K AE T")
        abstained = combine_answer(certain, "spelling-to-sound", "cat", "unknown", homograph=False)
        self.assertEqual(abstained["output"], "K AE T")
        other = {
            "input": "unhappy",
            "output": "un+happy",
            "status": "ok",
            "task": "word-composition",
            "trace": [{"detail": "un", "id": "morph:prefix:un", "layer": "morphology"}],
        }
        kept = combine_answer(other, "word-composition", "unhappy", "nope", homograph=False)
        self.assertEqual(kept["output"], "un+happy")
        unknown = {
            "input": "zzzz",
            "output": "unknown",
            "status": "unknown",
            "task": "phrasebook",
            "trace": [{"detail": "missing", "id": "phrase:miss", "layer": "phrasebook"}],
        }
        still = combine_answer(unknown, "phrasebook", "zzzz", "a guess", homograph=False)
        self.assertEqual(still["output"], "unknown")
        self.assertEqual(still["status"], "unknown")


class IsolationTests(unittest.TestCase):
    def test_core_never_imports_reservoir_or_neural_code(self):
        banned_roots = {"torch", "numpy", "np", "random"}
        banned_prefixes = ("pslm.neural", "pslm.hal", "pslm.baselines", "pslm.settings", "pslm.reservoir", "pslm.selfsup", "pslm.field")
        for path in (ROOT / "pslm" / "core").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.split(".")[0], banned_roots, path.name)
                    self.assertFalse(any(name.startswith(prefix) for prefix in banned_prefixes), name)

    def test_reservoir_sources_use_integer_arithmetic(self):
        banned_roots = {"torch", "numpy", "np", "random"}
        for name in ("prng.py", "substrate.py", "readout.py", "combine.py", "spec.py"):
            path = ROOT / "pslm" / "reservoir" / name
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Div):
                    self.fail(f"true division in {name}")
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    self.fail(f"float constant in {name}")
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module or ""]
                else:
                    continue
                for module in modules:
                    self.assertNotIn(module.split(".")[0], banned_roots, name)

    def test_flags_default_off_and_symbolic_bytes_stay_identical(self):
        self.assertFalse(Settings().reservoir_enabled)
        self.assertFalse(Settings().cybernetic_enabled)
        self.assertFalse(Settings().cybernetic_v1_enabled)
        for name in list(sys.modules):
            if name == "pslm.reservoir" or name.startswith("pslm.reservoir."):
                del sys.modules[name]
        from pslm.api import answer

        engine = Engine(ROOT / "data" / "stack")
        off = answer("spelling-to-sound", "cat")
        self.assertEqual(canonical(off), canonical(engine.answer("spelling-to-sound", "cat")))
        self.assertFalse(any(name.startswith("pslm.reservoir") for name in sys.modules))
        on = answer("word-composition", "unhappy", Settings(reservoir_enabled=True))
        symbolic_unhappy = engine.answer("word-composition", "unhappy")
        self.assertEqual(canonical(symbolic_unhappy), canonical(on["core"]))
        self.assertEqual(on["output"], "un+happy")
        ambiguous = answer("spelling-to-sound", "read", Settings(cybernetic_enabled=True))
        self.assertEqual(ambiguous["output"], "unknown")
        self.assertEqual(ambiguous["status"], "unknown")
        blob = " ".join(step["detail"] for step in ambiguous["trace"])
        self.assertIn("R EH D", blob)
        self.assertIn("R IY D", blob)
        self.assertEqual(canonical(ambiguous["core"]), canonical(engine.answer("spelling-to-sound", "read")))

    def test_historical_v1_flag_still_refuses_a_homograph(self):
        from pslm.api import answer

        got = answer("spelling-to-sound", "lead", Settings(cybernetic_v1_enabled=True))
        self.assertEqual(got["output"], "unknown")
        self.assertEqual(got["status"], "unknown")
        blob = " ".join(step["detail"] for step in got["trace"])
        self.assertIn("L EH D", blob)
        self.assertIn("L IY D", blob)

    def test_forward_cybernetic_flag_is_the_reservoir_alias(self):
        self.assertIn("cybernetic", MODES)
        self.assertIn("cybernetic_v1", MODES)
        self.assertIn("cybernetic_reservoir", MODES)
        self.assertIn("mlp", MODES)
        self.assertIn("symbolic", MODES)
        self.assertIn("self_supervised", MODES)
        for name, _size, _seed in SWEEP:
            self.assertIn(name, MODES)


if __name__ == "__main__":
    unittest.main()
