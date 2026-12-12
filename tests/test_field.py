"""Property tests for computable fields. The seed is fixed."""

from __future__ import annotations

import ast
import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.bench.run import MODES  # noqa: E402
from pslm.core.engine import Engine  # noqa: E402
from pslm.core.phonemes import RuleSet  # noqa: E402
from pslm.field.arithmetic import (  # noqa: E402
    cos_fraction,
    exp_fraction,
    pi_interval,
    sin_fraction,
    sqrt_fraction,
    two_pow,
)
from pslm.field.checks import PROBE_SEED, algebra_fields, holds, probe, sample_pair  # noqa: E402
from pslm.field.decide import decide  # noqa: E402
from pslm.field.domain import DomainError  # noqa: E402
from pslm.field.field import affine_field  # noqa: E402
from pslm.field.kernels import (  # noqa: E402
    NotContinuous,
    heat_kernel_field,
    heat_lipschitz,
    hyperfield_coordinate_field,
    refuse_hyperfield_extension,
    refuse_peak_count,
    refuse_reservoir_code_extension,
    time_wave_field,
)
from pslm.field.reservoir_field import field_answer, field_generate  # noqa: E402
from pslm.field.rules import first_span_decision, nrl_rule_field  # noqa: E402
from pslm.reservoir.readout import ReadoutModel  # noqa: E402
from pslm.reservoir.substrate import Reservoir, ReservoirSpec  # noqa: E402
from pslm.selfsup.fit import FitResult  # noqa: E402

SEED = PROBE_SEED


def _spec() -> ReservoirSpec:
    return ReservoirSpec(
        size=4,
        density_millis=100,
        seed=1,
        leak_num=0,
        leak_den=1,
        gain_shift=3,
        code_bits=4,
        clip=7,
        input_gain=1,
    )


def _model(choices) -> ReadoutModel:
    reservoir = Reservoir.generate(_spec())
    result = FitResult(
        choices=tuple(choices),
        audit=(),
        train_residual_per_epoch=(),
        snapshots=(),
        accepted=len(choices),
        halt="fixed_point",
        probe_matched=True,
    )
    return ReadoutModel(reservoir, result)


def _seed_choices(task: str, text: str, emissions: tuple[str, ...]):
    reservoir = Reservoir.generate(_spec())
    raw = text.strip().lower()
    if task == "ontology":
        parts = raw.split()
        state = reservoir.zeros()
        state = reservoir.step(state, parts[0])
        state = reservoir.step(state, parts[1])
        return [((task, reservoir.code(state), parts[1]), emissions[0])]
    if task == "phrasebook":
        symbols = raw.split() + ["|"]
    else:
        symbols = list(raw) + ["|"]
    state = reservoir.zeros()
    for symbol in symbols:
        state = reservoir.step(state, symbol)
    choices = []
    for nxt in emissions:
        choices.append(((task, reservoir.code(state), symbols[-1]), nxt))
        if nxt in {"$", "|"}:
            break
        symbols.append(nxt)
        state = reservoir.step(state, nxt)
    return choices


class ArithmeticTests(unittest.TestCase):
    def test_pi_sits_between_the_classical_bounds(self):
        pi = pi_interval(32)
        self.assertGreater(pi.lo, Fraction(333, 106))
        self.assertLess(pi.hi, Fraction(355, 113))
        self.assertLess(pi.width(), two_pow(-32))

    def test_sqrt_exp_and_trig_enclosures(self):
        root = sqrt_fraction(Fraction(4), 20)
        self.assertLessEqual(root.lo, 2)
        self.assertGreaterEqual(root.hi, 2)
        self.assertLess(root.width(), two_pow(-20))
        exponential = exp_fraction(Fraction(1), 20)
        self.assertGreater(exponential.lo, Fraction(2718, 1000))
        self.assertLess(exponential.hi, Fraction(2719, 1000))
        self.assertEqual(exp_fraction(Fraction(0), 8).lo, 1)
        self.assertEqual(cos_fraction(Fraction(0), 8).mid(), 1)
        self.assertEqual(sin_fraction(Fraction(0), 8).mid(), 0)
        turned = sin_fraction(Fraction(22, 7), 12)
        self.assertLess(abs(turned.mid()), Fraction(1, 50))


class ModulusPropertyTests(unittest.TestCase):
    def test_every_seed_and_composed_field_respects_its_modulus(self):
        for field in algebra_fields():
            field.check_modulus()
            slow = (not field.exact) or "heat" in field.name or "time" in field.name
            trials = 6 if slow else 16
            precisions = (3, 6) if slow else (1, 4, 8, 12)
            report = probe(field, SEED, trials, precisions)
            self.assertEqual(report["failures"], [], field.name)
            self.assertEqual(report["passed"], report["total"])
            self.assertGreater(report["total"], 0)
            again = probe(field, SEED, trials, precisions)
            self.assertEqual(report, again)

    def test_box_boundary_and_outside_point(self):
        exact = affine_field(1, 0)
        self.assertEqual(exact.eval(Fraction(-1), 5), Fraction(-1))
        self.assertEqual(exact.eval(Fraction(1), 5), Fraction(1))
        with self.assertRaises(DomainError):
            exact.eval(Fraction(1) + Fraction(1, 100), 4)
        heat = heat_kernel_field()
        corner = (Fraction(1), Fraction(-1))
        heat.domain.contains(corner)
        first = heat.eval(corner, 4)
        second = heat.eval(corner, 4)
        self.assertEqual(first, second)
        self.assertGreater(heat.eval((0, 0), 6), heat.eval((1, -1), 6))
        left, right = sample_pair(heat, __import__("random").Random(SEED), 4)
        self.assertTrue(holds(heat, left, right, 4))
        with self.assertRaises(DomainError):
            heat.eval((Fraction(1) + Fraction(1, 100), Fraction(0)), 4)

    def test_heat_constant_matches_the_derived_lipschitz_bound(self):
        heat = heat_kernel_field()
        self.assertEqual(heat.modulus.lipschitz, heat_lipschitz())
        self.assertGreater(heat.modulus.lipschitz, 0)
        reference = heat.eval((Fraction(1, 3), Fraction(-1, 5)), 10)
        coarse = heat.eval((Fraction(1, 3), Fraction(-1, 5)), 4)
        self.assertLessEqual(abs(reference - coarse), two_pow(-4) + two_pow(-10))

    def test_time_wave_is_continuous_and_peak_count_is_not(self):
        wave = time_wave_field((1,))
        self.assertEqual(wave.eval(Fraction(0), 4), 0)
        self.assertEqual(wave.eval(Fraction(1), 4), 0)
        self.assertNotEqual(wave.eval(Fraction(2), 5), wave.eval(Fraction(0), 5))
        with self.assertRaises(NotContinuous) as caught:
            refuse_peak_count()
        self.assertEqual(caught.exception.witness["outputs"], [1, 0])
        self.assertIn("no finite Lipschitz", str(caught.exception))

    def test_hyperfield_coordinates_match_the_integer_generator_and_refuse_a_real_extension(self):
        from pslm.neural.hyperfields import _atom

        field = hyperfield_coordinate_field("cat")
        vector = _atom("cat")
        for index, value in enumerate(vector):
            self.assertEqual(field.eval(index, 3), Fraction(int(value)))
        with self.assertRaises(NotContinuous) as caught:
            refuse_hyperfield_extension("cat")
        self.assertIn("discrete", str(caught.exception))
        with self.assertRaises(NotContinuous) as code:
            refuse_reservoir_code_extension()
        self.assertEqual(code.exception.witness["outputs"], [1, -1])

    def test_discrete_points_are_isolated(self):
        field = hyperfield_coordinate_field("dog")
        self.assertEqual(field.mu(1), field.mu(30))
        with self.assertRaises(DomainError):
            field.eval(10_000, 2)


class DecisionTests(unittest.TestCase):
    def test_ties_and_margins_at_the_error_bound_abstain(self):
        precision = 4
        error = two_pow(-precision)
        tie = decide((("a", Fraction(1, 2)), ("b", Fraction(1, 2))), precision)
        self.assertEqual(tie.symbol, "unknown")
        self.assertEqual(tie.status, "tie")
        self.assertFalse(tie.continuous)
        low = decide((("a", Fraction(1)), ("b", Fraction(1) - error)), precision)
        self.assertEqual(low.status, "low_margin")
        self.assertEqual(low.symbol, "unknown")
        clear = decide((("a", Fraction(1)), ("b", Fraction(1) - error - Fraction(1, 1024))), precision)
        self.assertEqual(clear.symbol, "a")
        self.assertEqual(clear.status, "selected")
        self.assertTrue(any(step["id"].startswith("discontinuous:") for step in clear.trace))
        again = decide((("a", Fraction(1)), ("b", Fraction(0))), precision)
        self.assertEqual(json.dumps(clear.as_dict(), sort_keys=True), json.dumps(clear.as_dict(), sort_keys=True))
        self.assertEqual(again.symbol, "a")
        empty = decide((), precision)
        self.assertEqual(empty.status, "empty")

    def test_rule_table_is_a_discrete_field_and_first_match_is_the_decision(self):
        rules = RuleSet.load(ROOT / "data" / "stack" / "nrl_rules.json")
        field = nrl_rule_field(rules)
        self.assertEqual(field.continuity, "discrete")
        self.assertEqual(field.eval(rules.rules[0]["id"], 9), 0)
        report = probe(field, SEED, 12, (1, 8))
        self.assertEqual(report["failures"], [])
        for word in ("cat", "dog", "replay"):
            decision = first_span_decision(rules, word, precision=4)
            normalized = rules.normalize(word)
            matches = rules.matching(normalized, 1)
            self.assertTrue(matches, word)
            self.assertEqual(decision.symbol, matches[0]["id"], word)
            self.assertEqual(decision.status, "selected", word)
            self.assertFalse(decision.continuous)


class ReservoirIdentityTests(unittest.TestCase):
    def test_field_wrapper_matches_the_readout_strings(self):
        choices = []
        choices.extend(_seed_choices("spelling-to-sound", "ab", ("K", "AE", "$")))
        choices.extend(_seed_choices("word-composition", "cat", ("c", "at", "$")))
        choices.extend(_seed_choices("phrasebook", "good morning", ("hello", "$")))
        choices.extend(_seed_choices("ontology", "dog IsA", ("animal",)))
        model = _model(choices)
        engine = Engine(ROOT / "data" / "stack")
        cases = (
            ("spelling-to-sound", "ab", "K AE"),
            ("word-composition", "cat", "c+at"),
            ("phrasebook", "good morning", "hello"),
            ("ontology", "dog IsA", "animal"),
            ("spelling-to-sound", "zzz", "unknown"),
        )
        for task, text, expected in cases:
            self.assertEqual(model.generate(task, text), expected)
            self.assertEqual(field_generate(model, task, text), expected)
            self.assertEqual(field_generate(model, task, text), model.generate(task, text))
            left = model.answer(engine, task, text)
            right = field_answer(model, engine, task, text)
            for key, value in left.items():
                self.assertEqual(right[key], value, key)
            self.assertIsInstance(right["field_trace"], list)
        homograph = "read"
        left = model.answer(engine, "spelling-to-sound", homograph)
        right = field_answer(model, engine, "spelling-to-sound", homograph)
        self.assertEqual(left["output"], "unknown")
        self.assertEqual(right["output"], left["output"])
        self.assertEqual(right["status"], left["status"])
        self.assertEqual(field_generate(model, "spelling-to-sound", "ab"), field_generate(model, "spelling-to-sound", "ab"))

    def test_modes_are_registered(self):
        for name in ("field_reservoir", "field_continuum", "field_gated"):
            self.assertIn(name, MODES)


class IsolationTests(unittest.TestCase):
    def test_core_does_not_import_the_field_package(self):
        banned = {"torch", "numpy", "np", "math"}
        banned_prefixes = ("pslm.neural", "pslm.hal", "pslm.baselines", "pslm.field", "pslm.reservoir")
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
                    self.assertNotIn(name.split(".")[0], banned, path.name)
                    self.assertFalse(any(name.startswith(prefix) for prefix in banned_prefixes), name)

    def test_guarantee_modules_do_not_import_neural_or_floats(self):
        banned_roots = {"torch", "numpy", "np", "math"}
        banned_prefixes = ("pslm.neural", "pslm.hal", "pslm.baselines")
        for path in (ROOT / "pslm" / "field").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.split(".")[0], banned_roots, f"{path.name} imports {name}")
                    self.assertFalse(any(name.startswith(prefix) for prefix in banned_prefixes), name)

    def test_document_carries_the_signatures_and_the_established_theorems(self):
        text = (ROOT / "docs" / "FIELD_GENERATOR.md").read_text(encoding="utf-8")
        self.assertIn(
            "newtype CReal = CReal (Int -> Rational); data Field = Field {modulus :: Int -> Int, eval :: Int -> Rational -> Rational}",
            text,
        )
        self.assertIn("def eval(self, q, n: int) -> Fraction", text)
        self.assertIn("Established result:", text)
        self.assertIn("Matiyasevich", text)
        self.assertIn("Tarski", text)
        self.assertIn("computable", text.lower())


if __name__ == "__main__":
    unittest.main()
