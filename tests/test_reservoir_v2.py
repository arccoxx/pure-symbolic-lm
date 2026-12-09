"""Version 2 substrate: it must forget its start, stay in range, and take numbers."""

import ast
import unittest
from pathlib import Path

from pslm.reservoir.prng import XorShift64Star
from pslm.reservoir.spec import COMMON_V2, make_spec, make_spec_v2
from pslm.reservoir.substrate import Reservoir
from pslm.reservoir.substrate_v2 import ONE, ReservoirSpecV2, ReservoirV2, clamp, signed_below

ROOT = Path(__file__).resolve().parents[1]
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _letters(count: int, seed: int = 5) -> list[str]:
    prng = XorShift64Star(seed)
    return [LETTERS[prng.next_u64() % 26] for _ in range(count)]


def _values(count: int, seed: int = 6) -> list[int]:
    prng = XorShift64Star(seed)
    return [signed_below(prng, ONE) for _ in range(count)]


def _random_state(size: int, seed: int) -> tuple[int, ...]:
    prng = XorShift64Star(seed)
    return tuple(signed_below(prng, ONE) for _ in range(size))


def _gap(a, b) -> int:
    return max(abs(x - y) for x, y in zip(a, b))


class SubstrateV2(unittest.TestCase):
    def test_same_spec_is_byte_identical_and_another_seed_is_not(self):
        first = ReservoirV2.generate(make_spec_v2(48, 0))
        second = ReservoirV2.generate(make_spec_v2(48, 0))
        self.assertEqual(first.substrate_bytes(), second.substrate_bytes())
        self.assertEqual(first.sha256(), second.sha256())
        self.assertNotEqual(first.sha256(), ReservoirV2.generate(make_spec_v2(48, 1)).sha256())
        self.assertEqual(first.learned_parameters(), 0)

    def test_precommitted_settings_satisfy_the_contraction_bound(self):
        spec = make_spec_v2()
        logged = spec.as_dict()
        self.assertEqual(logged["version"], 2)
        self.assertLess(logged["contraction_num"], logged["contraction_den"])
        self.assertEqual((COMMON_V2["gain_num"], COMMON_V2["gain_shift"]), (7, 5))
        self.assertEqual((COMMON_V2["rate_num"], COMMON_V2["rate_den"]), (1, 5))
        self.assertEqual((COMMON_V2["input_amp"], COMMON_V2["bias_amp"]), (8192, 4096))
        for value in logged.values():
            self.assertIsInstance(value, int)

    def test_a_spec_that_is_not_a_contraction_is_refused(self):
        with self.assertRaises(ValueError):
            ReservoirSpecV2(48, 100, 0, 8, 5, 1, 5, ONE, 0, 10)  # degree 4 * 8 = 32, not below 32
        with self.assertRaises(ValueError):
            ReservoirSpecV2(48, 100, 0, 7, 5, 6, 5, ONE, 0, 10)  # update rate above 1

    def test_states_stay_in_range_and_stepping_does_not_edit_the_substrate(self):
        res = ReservoirV2.generate(make_spec_v2(48, 0))
        before = res.substrate_bytes()
        state = res.zeros()
        for symbol, value in zip(_letters(300), _values(300)):
            state = res.step(state, symbol)
            self.assertTrue(all(isinstance(v, int) and -ONE <= v <= ONE for v in state))
            state = res.step_value(state, value)
            self.assertTrue(all(isinstance(v, int) and -ONE <= v <= ONE for v in state))
        self.assertEqual(res.substrate_bytes(), before)

    def test_two_starts_converge_on_symbols_and_on_values(self):
        for seed in (0, 1, 2):
            res = ReservoirV2.generate(make_spec_v2(48, seed))
            a, b = res.zeros(), _random_state(48, 99 + seed)
            first_gap = None
            for index, symbol in enumerate(_letters(200, seed + 5), 1):
                a, b = res.step(a, symbol), res.step(b, symbol)
                if index == 1:
                    first_gap = _gap(a, b)
            self.assertGreater(first_gap, ONE // 4)
            self.assertLessEqual(_gap(a, b), 2, f"symbols, seed {seed}")
            a, b = res.zeros(), _random_state(48, 199 + seed)
            for value in _values(200, seed + 6):
                a, b = res.step_value(a, value), res.step_value(b, value)
            self.assertLessEqual(_gap(a, b), 2, f"values, seed {seed}")

    def test_version_1_does_not_converge_on_the_same_input(self):
        res = Reservoir.generate(make_spec(48, 0))
        prng = XorShift64Star(99)
        a, b = res.zeros(), tuple(signed_below(prng, 127) for _ in range(48))
        for symbol in _letters(200):
            a, b = res.step(a, symbol), res.step(b, symbol)
        self.assertGreaterEqual(sum(x != y for x, y in zip(a, b)), 40)

    def test_nearby_values_give_nearby_states_and_far_values_do_not(self):
        res = ReservoirV2.generate(make_spec_v2(48, 0))
        state = res.zeros()
        for value in _values(50):
            state = res.step_value(state, value)
        base = res.step_value(state, 1000)
        near = res.step_value(state, 1010)
        far = res.step_value(state, -3000)
        self.assertLessEqual(_gap(base, near), 8)
        self.assertGreater(_gap(base, far), 200)
        self.assertEqual(res.step_value(state, 5 * ONE), res.step_value(state, ONE))  # input is clamped

    def test_symbols_are_hashed_and_distinct(self):
        res = ReservoirV2.generate(make_spec_v2(48, 0))
        self.assertEqual(res.input_weights("a"), res.input_weights("a"))
        self.assertNotEqual(res.input_weights("a"), res.input_weights("b"))
        self.assertNotEqual(res.step(res.zeros(), "a"), res.step(res.zeros(), "b"))
        self.assertEqual(len(res.code(res.step(res.zeros(), "a"))), 10)

    def test_helpers(self):
        self.assertEqual((clamp(5, 3), clamp(-5, 3), clamp(2, 3)), (3, -3, 2))
        prng = XorShift64Star(1)
        draws = [signed_below(prng, 4) for _ in range(500)]
        self.assertEqual((min(draws), max(draws)), (-4, 4))
        self.assertEqual(signed_below(prng, 0), 0)

    def test_source_uses_integer_arithmetic_only(self):
        tree = ast.parse((ROOT / "pslm" / "reservoir" / "substrate_v2.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, ast.Div)
            if isinstance(node, ast.Constant):
                self.assertNotIsInstance(node.value, float)
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                modules = [node.module or ""]
            else:
                continue
            for module in modules:
                self.assertNotIn(module.split(".")[0], {"torch", "numpy", "np", "random"})


if __name__ == "__main__":
    unittest.main()
