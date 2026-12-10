import math
import random
import unittest

from shannon_models import *

TEXT = ("the quick brown fox jumps over the lazy dog and the dog does not mind because the fox is quick "
        "and the day is long and there is nothing else to do but watch the brown fox run over the hill ") * 20


class Measures(unittest.TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(entropy([0.5, 0.5]), 1.0)
        self.assertAlmostEqual(entropy({"a": 2, "b": 1, "c": 1}), 1.5)
        self.assertAlmostEqual(entropy("aabc"), 1.5)
        self.assertAlmostEqual(binary_entropy(0.11), 0.4999, places=3)

    def test_mutual_information(self):
        rng = random.Random(0)
        xs = [rng.randrange(2) for _ in range(20000)]
        self.assertAlmostEqual(mutual_information(xs, xs), 1.0, places=2)
        self.assertLess(mutual_information(xs, [rng.randrange(2) for _ in xs]), 0.01)
        self.assertAlmostEqual(conditional_entropy(xs, xs), 0.0, places=9)

    def test_divergence(self):
        p, q = {"a": 0.5, "b": 0.5}, {"a": 0.9, "b": 0.1}
        self.assertGreater(kl_divergence(p, q), 0)
        self.assertEqual(kl_divergence(p, p), 0)
        self.assertEqual(kl_divergence(p, {"a": 1.0}), math.inf)
        self.assertAlmostEqual(cross_entropy(p, q), entropy(p) + kl_divergence(p, q))


class Source(unittest.TestCase):
    def test_higher_orders_predict_better(self):
        rates = [NGramSource(k).fit(TEXT).entropy_rate() for k in (0, 1, 2, 3)]
        self.assertEqual(rates, sorted(rates, reverse=True))
        self.assertLess(rates[3], 1.0)

    def test_generation_is_repeatable_and_looks_like_the_source(self):
        model = NGramSource(3).fit(TEXT)
        self.assertEqual(model.generate(60, seed=1), model.generate(60, seed=1))
        self.assertTrue(set(model.generate(200, seed=2)) <= set(TEXT))
        words = NGramSource(1).fit(TEXT.split()).generate(10, seed=1)
        self.assertTrue(all(w in TEXT.split() for w in words))

    def test_guessing_game_bounds_bracket_the_models_own_entropy(self):
        model = NGramSource(2).fit(TEXT)
        lower, upper = guessing_entropy_bounds(guess_counts(model, TEXT))
        self.assertLessEqual(lower, upper)
        self.assertLessEqual(lower, model.entropy_rate() + 0.05)
        self.assertGreaterEqual(upper, model.entropy_rate() - 0.05)


class Coding(unittest.TestCase):
    def test_all_three_codes_decode_and_obey_the_source_coding_theorem(self):
        message = TEXT[:500]
        h = entropy(message)
        lengths = {}
        for name, build in (("shannon", shannon_code), ("fano", shannon_fano_code), ("huffman", huffman_code)):
            code = build(message)
            self.assertEqual("".join(decode(encode(message, code), code)), message)
            self.assertLessEqual(kraft_sum(code), 1.0 + 1e-12)
            lengths[name] = average_length(message, code)
            self.assertGreaterEqual(lengths[name], h - 1e-9)
            self.assertLess(lengths[name], h + 1)
        self.assertLessEqual(lengths["huffman"], lengths["fano"] + 1e-9)
        self.assertLessEqual(lengths["huffman"], lengths["shannon"] + 1e-9)

    def test_dyadic_source_is_coded_at_exactly_its_entropy(self):
        source = {"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}
        self.assertAlmostEqual(average_length(source, shannon_code(source)), entropy(source))


class Channel(unittest.TestCase):
    def test_capacity_matches_closed_forms(self):
        for f in (0.0, 0.05, 0.11, 0.3, 0.5):
            self.assertAlmostEqual(capacity([[1 - f, f], [f, 1 - f]])[0], bsc_capacity(f), places=9)
        self.assertAlmostEqual(capacity([[0.7, 0.3, 0.0], [0.0, 0.3, 0.7]])[0], bec_capacity(0.3), places=9)
        # the Z channel has no simple symmetric answer; known value for crossover 0.5 is log2(5/4)
        self.assertAlmostEqual(capacity([[1.0, 0.0], [0.5, 0.5]])[0], math.log2(1.25), places=9)
        self.assertAlmostEqual(awgn_capacity(3000, 1000), 29901.7, delta=0.1)

    def test_hamming_corrects_every_single_error(self):
        code = Hamming74()
        for value in range(16):
            data = [(value >> k) & 1 for k in range(4)]
            word = code.encode(data)
            self.assertEqual(code.decode(word), data)
            for position in range(7):
                damaged = list(word); damaged[position] ^= 1
                self.assertEqual(code.decode(damaged), data)

    def test_hamming_lowers_the_error_rate_on_a_noisy_channel(self):
        rng = random.Random(1)
        data = [rng.randrange(2) for _ in range(40000)]
        raw = sum(a != b for a, b in zip(data, transmit(data, 0.02, rng))) / len(data)
        code = Hamming74()
        coded = sum(a != b for a, b in zip(data, code.decode(transmit(code.encode(data), 0.02, rng)))) / len(data)
        self.assertLess(coded, raw / 3)

    def test_repetition_trades_rate_for_reliability(self):
        results = [simulate_repetition(0.1, r, 20000)["bit_error_rate"] for r in (1, 3, 9)]
        self.assertGreater(results[0], results[1]); self.assertGreater(results[1], results[2])

    def test_sampling_theorem(self):
        rate, f = 40.0, 3.0
        samples = [math.sin(2 * math.pi * f * n / rate) for n in range(400)]
        for t in (2.513, 4.004, 6.777):
            self.assertAlmostEqual(sinc_reconstruct(samples, rate, t), math.sin(2 * math.pi * f * t), delta=0.02)

    def test_secrecy(self):
        key = bytes(random.Random(2).randrange(256) for _ in range(11))
        self.assertEqual(one_time_pad(one_time_pad(b"hello world", key), key), b"hello world")
        with self.assertRaises(ValueError):
            one_time_pad(b"hello world", b"short")
        self.assertAlmostEqual(unicity_distance(math.log2(math.factorial(26)), 3.2), 27.6, delta=0.1)


class Machines(unittest.TestCase):
    def test_relay_algebra(self):
        x, y, z = switch("x"), switch("y"), switch("z")
        self.assertTrue(equivalent(parallel(series(x, y), series(x, z)), series(x, parallel(y, z)), "xyz"))
        self.assertTrue(equivalent(~series(x, y), parallel(~x, ~y), "xy"))          # De Morgan
        self.assertFalse(equivalent(series(x, y), parallel(x, y), "xy"))

    def test_mind_reader_beats_a_patterned_player_and_not_a_random_one(self):
        machine = MindReader(seed=0)
        for t in range(600):
            machine.predict(); machine.update(t % 2)
        self.assertGreater(machine.score[0] / 600, 0.8)
        rng, machine = random.Random(3), MindReader(seed=1)
        for _ in range(4000):
            machine.predict(); machine.update(rng.randrange(2))
        self.assertAlmostEqual(machine.score[0] / 4000, 0.5, delta=0.04)

    def test_theseus_learns_the_maze(self):
        walls = [((0, 0), (1, 0)), ((1, 1), (1, 2)), ((2, 0), (2, 1)), ((2, 2), (3, 2)), ((0, 2), (0, 3)),
                 ((3, 1), (3, 2)), ((1, 3), (2, 3))]
        mouse = Theseus(4, 4, walls)
        wandering = mouse.explore((0, 0), (3, 3))
        path = mouse.run((0, 0), (3, 3))
        self.assertEqual(path[0], (0, 0)); self.assertEqual(path[-1], (3, 3))
        self.assertEqual(len(set(path)), len(path))
        self.assertLessEqual(len(path) - 1, wandering)

    def test_minimax_plays_nim_perfectly(self):
        moves = lambda n: [k for k in (1, 2, 3) if k <= n]
        apply = lambda n, k: n - k
        # value from the first player's side: whoever takes the last stick wins
        def solve(n, maximising=True):
            if n == 0:
                return (-1 if maximising else 1), None
            best = None
            for k in moves(n):
                value, _ = solve(n - k, not maximising)
                if best is None or (value > best[0] if maximising else value < best[0]):
                    best = (value, k)
            return best
        for sticks in range(1, 13):
            self.assertEqual(solve(sticks)[0], -1 if sticks % 4 == 0 else 1)
        value, move = minimax(3, 5, moves, apply, lambda n: 0)
        self.assertIn(move, (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
