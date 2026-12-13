"""The circuit scorer in side/evolvable-logic must agree with ordinary arithmetic."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evolvable-logic"))

import evolve_nand as e


def hand_built_adder():
    gates = []

    def nand(a, b):
        gates.append((a, b))
        return e.INPUTS + len(gates) - 1

    a1, a0, b1, b0 = 0, 1, 2, 3
    n1 = nand(a0, b0); s0 = nand(nand(a0, n1), nand(b0, n1)); c0 = nand(n1, n1)       # half adder, 5 gates
    m1 = nand(a1, b1); x = nand(nand(a1, m1), nand(b1, m1))                            # full adder, 9 gates
    m4 = nand(x, c0); s1 = nand(nand(x, m4), nand(c0, m4)); c1 = nand(m1, m4)
    genes = [v for pair in gates for v in pair]
    genes += [0, 0] * (e.GATES - len(gates))
    return genes + [c1, s1, s0], len(gates)


class Scoring(unittest.TestCase):
    def test_hand_built_adder_is_perfect_and_uses_14_gates(self):
        genes, count = hand_built_adder()
        self.assertEqual(count, e.HAND_DESIGN_GATES)
        self.assertEqual(e.score(genes), 48)
        self.assertTrue(e.check_by_plain_arithmetic(genes))
        self.assertEqual(e.gates_used(genes), 14)

    def test_breaking_one_wire_is_caught(self):
        genes, _ = hand_built_adder()
        genes[0] = 0                                   # first gate now reads a1 instead of a0
        self.assertLess(e.score(genes), 48)
        self.assertFalse(e.check_by_plain_arithmetic(genes))

    def test_fast_score_and_plain_check_always_agree(self):
        rng = random.Random(0)
        for _ in range(2000):
            genes = e.random_circuit(rng)
            self.assertEqual(e.score(genes) == 48, e.check_by_plain_arithmetic(genes))

    def test_signals_only_flow_forward(self):
        rng = random.Random(1)
        genes = e.mutate(e.random_circuit(rng), rng)
        for g in range(e.GATES):
            self.assertLess(max(genes[2 * g], genes[2 * g + 1]), e.INPUTS + g)

    def test_evolution_solves_it_on_a_seed(self):
        best, used, genes = e.run_evolution(0)
        self.assertEqual(best, 48)
        self.assertTrue(e.check_by_plain_arithmetic(genes))
        self.assertLessEqual(used, e.BUDGET)


if __name__ == "__main__":
    unittest.main()
