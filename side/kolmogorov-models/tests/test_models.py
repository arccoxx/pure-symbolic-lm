import math
import os
import random
import unittest

from kolmogorov_models import (AdditiveModel, MarkovChain, MarkovOrderSelector, NCDClassifier,
                               PolynomialDegreeSelector, ProbabilitySpace, complexity, conditional_complexity,
                               k41_spectrum, kolmogorov_sf, ks_one_sample, ks_two_sample, ncd,
                               randomness_deficiency, spectral_slope)


class Complexity(unittest.TestCase):
    def test_regular_data_compresses_and_random_data_does_not(self):
        self.assertLess(complexity(b"ab" * 5000), 8 * 200)
        noise = os.urandom(5000)
        self.assertGreaterEqual(complexity(noise), 8 * 5000)
        self.assertEqual(randomness_deficiency(noise), 0)
        self.assertGreater(randomness_deficiency(b"ab" * 5000), 8 * 9000)

    def test_knowing_the_answer_makes_it_cheap(self):
        rng = random.Random(0)
        text = bytes(rng.randrange(256) for _ in range(3000))
        self.assertLess(conditional_complexity(text, given=text), 0.05 * complexity(text))

    def test_distance(self):
        rng = random.Random(1)
        a = bytes(rng.randrange(256) for _ in range(4000))
        b = bytes(rng.randrange(256) for _ in range(4000))
        self.assertLess(ncd(a, a), 0.1)
        self.assertGreater(ncd(a, b), 0.9)

    def test_classifier_tells_languages_apart_without_features(self):
        english = ["the cat sat on the mat and looked at the dog", "she went to the market to buy some bread",
                   "it was the best of days and the worst of nights", "where are you going with that old book"]
        french = ["le chat est sur la table et regarde le chien", "elle va au marche pour acheter du pain",
                  "nous avons mange dans un petit restaurant hier soir", "ou est la gare la plus proche de la ville"]
        model = NCDClassifier(k=3).fit(english + french, ["en"] * 4 + ["fr"] * 4)
        self.assertEqual(model.predict(["the dog and the cat went to the old market",
                                        "le chien et le chat sont dans la ville"]), ["en", "fr"])


class DescriptionLength(unittest.TestCase):
    def test_finds_the_order_of_a_markov_source(self):
        rng = random.Random(3)
        seq = [0, 1]
        for _ in range(4000):                       # order 2: next bit depends on the last two
            p = {(0, 0): 0.9, (0, 1): 0.2, (1, 0): 0.7, (1, 1): 0.1}[(seq[-2], seq[-1])]
            seq.append(1 if rng.random() < p else 0)
        self.assertEqual(MarkovOrderSelector(6).fit(seq).order_, 2)
        coin = [rng.randrange(2) for _ in range(4000)]
        self.assertEqual(MarkovOrderSelector(6).fit(coin).order_, 0)

    def test_finds_the_degree_of_a_noisy_cubic(self):
        rng = random.Random(4)
        xs = [i / 20 - 2 for i in range(81)]
        ys = [x ** 3 - 2 * x + rng.gauss(0, 0.3) for x in xs]
        model = PolynomialDegreeSelector(8).fit(xs, ys)
        self.assertEqual(model.degree_, 3)
        self.assertAlmostEqual(model.predict([1.0])[0], -1.0, delta=0.25)


class Statistics(unittest.TestCase):
    def test_axioms_are_enforced(self):
        with self.assertRaises(ValueError):
            ProbabilitySpace({"a": 0.5, "b": 0.6})
        with self.assertRaises(ValueError):
            ProbabilitySpace({"a": 1.5, "b": -0.5})
        die = ProbabilitySpace({i: 1 / 6 for i in range(1, 7)})
        self.assertAlmostEqual(die.p(lambda o: o % 2 == 0), 0.5)
        self.assertAlmostEqual(die.given(lambda o: o == 6, lambda o: o % 2 == 0), 1 / 3)
        self.assertAlmostEqual(die.expect(lambda o: o), 3.5)
        self.assertTrue(die.independent(lambda o: o % 2 == 0, lambda o: o <= 2))
        self.assertFalse(die.independent(lambda o: o % 2 == 0, lambda o: o <= 3))

    def test_kolmogorov_distribution_known_values(self):
        self.assertAlmostEqual(kolmogorov_sf(1.3581), 0.05, places=3)      # the classic 5% critical value
        self.assertAlmostEqual(kolmogorov_sf(1.6276), 0.01, places=3)

    def test_ks_agrees_with_scipy_when_scipy_is_present(self):
        rng = random.Random(5)
        a = [rng.gauss(0, 1) for _ in range(400)]
        b = [rng.gauss(0.5, 1) for _ in range(300)]
        normal = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
        one, two = ks_one_sample(a, normal), ks_two_sample(a, b)
        self.assertGreater(one["p_value"], 0.05)
        self.assertLess(two["p_value"], 1e-6)
        try:
            from scipy import stats
        except ImportError:
            return
        self.assertAlmostEqual(one["statistic"], stats.kstest(a, "norm").statistic, places=12)
        self.assertAlmostEqual(two["statistic"], stats.ks_2samp(a, b).statistic, places=12)
        self.assertAlmostEqual(one["p_value"], stats.kstest(a, "norm").pvalue, delta=0.02)

    def test_chapman_kolmogorov(self):
        chain = MarkovChain([[0.9, 0.1, 0.0], [0.2, 0.5, 0.3], [0.1, 0.1, 0.8]])
        five, two, three = chain.n_step(5), chain.n_step(2), chain.n_step(3)
        product = MarkovChain._multiply(two, three)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(five[i][j], product[i][j], places=12)
        pi = chain.stationary()
        self.assertAlmostEqual(sum(pi), 1.0)
        for j in range(3):
            self.assertAlmostEqual(pi[j], sum(pi[i] * chain.P[i][j] for i in range(3)), places=10)
        self.assertFalse(chain.reversible())
        self.assertTrue(MarkovChain([[0.5, 0.5], [0.25, 0.75]]).reversible())

    def test_turbulence_slope(self):
        ks = [2 ** i for i in range(1, 10)]
        self.assertAlmostEqual(spectral_slope(ks, [k41_spectrum(k, 0.1) for k in ks]), -5 / 3, places=10)


class Superposition(unittest.TestCase):
    def data(self, f, n=400, seed=6):
        rng = random.Random(seed)
        X = [[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(n)]
        return X, [f(a, b) for a, b in X]

    def test_additive_model_fits_an_additive_function_exactly_enough(self):
        X, y = self.data(lambda a, b: math.sin(3 * a) + b * b)
        Xt, yt = self.data(lambda a, b: math.sin(3 * a) + b * b, seed=7)
        self.assertGreater(AdditiveModel(harmonics=6).fit(X, y).score(Xt, yt), 0.99)

    def test_additive_model_cannot_fit_a_product_and_the_two_layer_model_can(self):
        X, y = self.data(lambda a, b: a * b)
        Xt, yt = self.data(lambda a, b: a * b, seed=8)
        self.assertLess(AdditiveModel(harmonics=6).fit(X, y).score(Xt, yt), 0.1)
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed")
        from kolmogorov_models import KolmogorovArnoldRegressor
        self.assertGreater(KolmogorovArnoldRegressor(steps=1500).fit(X, y).score(Xt, yt), 0.9)


if __name__ == "__main__":
    unittest.main()
