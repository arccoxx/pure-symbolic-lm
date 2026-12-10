import itertools
import math
import unittest

from solomonoff_models import (BayesMixture, ContextTreeWeighting, FixedSource, KTEstimator, LaplaceRule,
                               LevinSearch, MarkovModel, UniversalMixture, program_bits, programs, run,
                               squared_error_total, to_bits, well_formed)


def kt_probability(zeros, ones):
    p, z, o = 1.0, 0, 0
    for _ in range(zeros):
        p *= (z + 0.5) / (z + o + 1); z += 1
    for _ in range(ones):
        p *= (o + 0.5) / (z + o + 1); o += 1
    return p


def tree_shapes(depth):
    """Every tree model of depth <= depth, as a set of leaf contexts (most recent bit first)."""
    def grow(context):
        yield [context]
        if len(context) < depth:
            for left in grow(context + (0,)):
                for right in grow(context + (1,)):
                    yield left + right
    return list(grow(()))


def brute_force_ctw(bits, depth):
    """Sum over every tree model of 2^-cost * product of KT probabilities at its leaves."""
    padded = [0] * depth + list(bits)
    total = 0.0
    for leaves in tree_shapes(depth):
        cost = sum(1 for leaf in leaves if len(leaf) < depth) + (len(leaves) - 1)   # one bit per node not at full depth
        probability = 1.0
        for leaf in leaves:
            zeros = ones = 0
            for t in range(depth, len(padded)):
                recent = tuple(padded[t - 1 - k] for k in range(len(leaf)))
                if recent == leaf:
                    if padded[t]: ones += 1
                    else: zeros += 1
            probability *= kt_probability(zeros, ones)
        total += 2.0 ** -cost * probability
    return total


class Basics(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(to_bits("0110"), [0, 1, 1, 0])
        self.assertEqual(to_bits(b"\x80"), [1, 0, 0, 0, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            to_bits("012")

    def test_laplace_rule_of_succession(self):
        self.assertAlmostEqual(LaplaceRule().fit("1111").p_one(), 5 / 6)
        self.assertAlmostEqual(KTEstimator().fit("1111").p_one(), 4.5 / 5)

    def test_every_model_gives_probabilities_that_sum_to_one_over_all_strings(self):
        for make in (LaplaceRule, KTEstimator, lambda: MarkovModel(2), lambda: ContextTreeWeighting(3),
                     lambda: BayesMixture([KTEstimator(), MarkovModel(1)])):
            model = make()
            total = sum(2.0 ** -model.bits(s) for s in itertools.product((0, 1), repeat=7))
            self.assertAlmostEqual(total, 1.0, places=9)

    def test_generate_is_repeatable(self):
        model = MarkovModel(2)
        a = model.fit("0110110110").generate(20, seed=3)
        b = model.fit("0110110110").generate(20, seed=3)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 20)


class ContextTrees(unittest.TestCase):
    def test_recursion_equals_the_sum_over_every_tree(self):
        for depth in (0, 1, 2, 3):
            for bits in ("0", "1101", "0110110", "000100010001", "101100111000"):
                model = ContextTreeWeighting(depth)
                fast = 2.0 ** -model.bits(bits)
                self.assertAlmostEqual(fast, brute_force_ctw(to_bits(bits), depth), places=12,
                                       msg=f"depth {depth} bits {bits}")

    def test_number_of_trees_grows_doubly_exponentially(self):
        self.assertEqual([len(tree_shapes(d)) for d in range(4)], [1, 2, 5, 26])

    def test_peeking_does_not_change_the_model(self):
        model = ContextTreeWeighting(4).fit("0110110")
        before = (dict((k, list(v)) for k, v in model.nodes.items()), list(model.history))
        model.p_one(); model.predict_proba()
        self.assertEqual(before, (dict((k, list(v)) for k, v in model.nodes.items()), list(model.history)))

    def test_learns_a_period_three_pattern(self):
        self.assertLess(ContextTreeWeighting(6).score("011" * 60), 0.12)
        self.assertGreater(ContextTreeWeighting(0).score("011" * 60), 0.9)

    def test_redundancy_bound_against_the_true_markov_source(self):
        import random
        rng = random.Random(1)
        table = {(0,): 0.9, (1,): 0.2}       # P(next=1 | last bit)
        bits, last, ideal = [], 0, 0.0
        for _ in range(2000):
            p = table[(last,)]
            bit = 1 if rng.random() < p else 0
            ideal += -math.log2(p if bit else 1 - p)
            bits.append(bit); last = bit
        used = ContextTreeWeighting(5).bits(bits)
        leaves, shape_bits = 2, 3
        self.assertLessEqual(used - ideal, shape_bits + leaves * (0.5 * math.log2(2000 / leaves) + 1) + 1)


class Mixtures(unittest.TestCase):
    def sources(self):
        return [FixedSource(lambda h, p=p: p) for p in (0.1, 0.3, 0.5, 0.7, 0.9)]

    def test_prior_must_be_a_semimeasure(self):
        with self.assertRaises(ValueError):
            BayesMixture(self.sources(), [1, 1, 1, 1, 1])

    def test_posterior_finds_the_source(self):
        import random
        rng = random.Random(0)
        mixture = BayesMixture(self.sources())
        mixture.fit([1 if rng.random() < 0.7 else 0 for _ in range(600)])
        self.assertEqual(max(range(5), key=lambda i: mixture.posterior()[i]), 3)

    def test_solomonoff_error_bound_holds(self):
        mixture = BayesMixture(self.sources(), [1, 2, 3, 4, 4])
        for index in range(5):
            measured = squared_error_total(mixture, index, length=300, runs=800, seed=index)
            self.assertLessEqual(measured, mixture.error_bound(index))


class Machine(unittest.TestCase):
    def test_programs(self):
        self.assertEqual(run("+.", 6, 100)[0], [1, 0, 1, 0, 1, 0])
        self.assertEqual(run("+[.]", 4, 100)[0], [1, 1, 1, 1])
        self.assertEqual(run("[", 4, 100)[0], [])
        self.assertTrue(well_formed("[[]]")); self.assertFalse(well_formed("]["))

    def test_prior_weights_form_a_semimeasure(self):
        # all strings of each length together weigh 2^-(n+1); summed over n that is at most 1
        for n in range(1, 5):
            total = sum(2.0 ** -program_bits("".join(p)) for p in itertools.product("+.><[]", repeat=n))
            self.assertAlmostEqual(total, 2.0 ** -(n + 1))

    def test_step_budget_stops_a_program_that_never_prints_again(self):
        output, steps = run(".+[>+]", 10, 500)
        self.assertEqual(steps, 500)
        self.assertLess(len(output), 10)


class Universal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = UniversalMixture(max_length=5, max_steps=200, horizon=32)

    def test_predicts_simple_patterns(self):
        self.assertLess(self.model.fit("0101010101").p_one(), 0.05)
        self.assertGreater(self.model.fit("1111111111").p_one(), 0.95)
        self.assertLess(self.model.fit("0010010010").p_one(), 0.05)

    def test_shortest_explanation_comes_first(self):
        top = self.model.fit("0101010101").explanations(1)[0]
        self.assertEqual(top["program"], ".+")

    def test_is_a_semimeasure(self):
        for n in (1, 3, 6):
            total = 0.0
            for s in itertools.product((0, 1), repeat=n):
                self.model.fit(s); total += self.model.mass()
            self.assertLessEqual(total, 1.0)

    def test_says_so_when_nothing_explains_the_data(self):
        self.model.fit("0110100110010110")        # Thue-Morse: no program this short writes it
        self.assertEqual(self.model.complexity(), math.inf)
        self.assertEqual(self.model.p_one(), 0.5)

    def test_levin_search_finds_a_shortest_program(self):
        found = LevinSearch(max_length=5).search("0010010010")
        self.assertEqual(run(found["program"], 10, 1000)[0], to_bits("0010010010"))
        self.assertEqual(len(found["program"]), min(len(p) for p in programs(5) if run(p, 10, 400)[0] == to_bits("0010010010")))
        self.assertIsNone(LevinSearch(max_length=3, max_phase=20).search("0110100110010110"))


if __name__ == "__main__":
    unittest.main()
