"""The three-word Bayesian back-off model, its exact search, and the logged run."""

import itertools
import json
import random
import unittest
from pathlib import Path

from pslm.order.table import END, START, BigramTable, unscramble
from pslm.order.trigram import TrigramModel, unscramble3

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "benchmarks" / "order_v3_results.jsonl"
PHRASES = [
    "the cat sat down", "the cat ran home", "a dog sat", "the dog ran home fast", "a cat sat down there",
    "the big dog sat", "a big cat ran", "down the road the dog ran", "the cat sat on the mat",
]


def _model(strength: float, count: bool = True) -> TrigramModel:
    table = BigramTable.from_phrases(PHRASES)
    vocabulary = {w for p in PHRASES for w in p.split()} | {START, END}
    model = TrigramModel(table, strength)
    if count:
        for phrase in PHRASES:
            model.add(phrase.split(), vocabulary)
    return model


class Estimate(unittest.TestCase):
    def test_unseen_context_is_exactly_the_two_word_estimate(self):
        model = _model(4.0)
        self.assertEqual(model.context.get(("mat", "dog"), 0), 0)
        self.assertEqual(model.prob("mat", "dog", "sat"), model.bigram.prob("dog", "sat"))

    def test_seen_context_is_the_posterior_mean(self):
        model = _model(4.0)
        seen = model.context[("the", "cat")]
        hits = model.triple[("the", "cat", "sat")]
        self.assertEqual((seen, hits), (3, 2))
        want = (hits + 4.0 * model.bigram.prob("cat", "sat")) / (seen + 4.0)
        self.assertAlmostEqual(model.prob("the", "cat", "sat"), want)
        # A weak prior trusts the three-word count; a strong prior stays near the two-word estimate.
        weak, strong = _model(0.01), _model(10000.0)
        self.assertAlmostEqual(weak.prob("the", "cat", "sat"), 2 / 3, places=2)
        self.assertAlmostEqual(strong.prob("the", "cat", "sat"), strong.bigram.prob("cat", "sat"), places=3)

    def test_probabilities_over_next_words_sum_to_about_one(self):
        model = _model(2.0)
        words = sorted({w for p in PHRASES for w in p.split()} | {END})
        self.assertAlmostEqual(sum(model.prob("the", "cat", w) for w in words), 1.0, places=1)

    def test_vocabulary_filter_drops_other_triples(self):
        table = BigramTable.from_phrases(PHRASES)
        model = TrigramModel(table)
        model.add("the cat sat down".split(), {START, "the", "cat", "sat"})
        self.assertEqual(set(model.triple), {(START, "the", "cat"), ("the", "cat", "sat")})
        self.assertEqual(model.context[("cat", "sat")], 1)


class Search(unittest.TestCase):
    def test_matches_brute_force(self):
        vocabulary = sorted({w for p in PHRASES for w in p.split()})
        rng = random.Random(1)
        for strength in (0.5, 64.0):
            model = _model(strength)
            for _ in range(120):
                bag = [rng.choice(vocabulary) for _ in range(rng.randint(2, 6))]
                answer = unscramble3(model, bag)
                self.assertEqual(sorted(answer), sorted(bag))
                self.assertEqual(model.total(answer), max(model.total(p) for p in itertools.permutations(bag)))

    def test_ignores_input_order_and_handles_small_bags(self):
        model = _model(4.0)
        for perm in itertools.permutations(["mat", "the", "on", "sat", "cat", "the"]):
            self.assertEqual(unscramble3(model, list(perm)), ["the", "cat", "sat", "on", "the", "mat"])
            break
        self.assertEqual(unscramble3(model, list(reversed(["the", "cat", "sat", "on", "the", "mat"]))),
                         ["the", "cat", "sat", "on", "the", "mat"])
        self.assertEqual(unscramble3(model, []), [])
        self.assertEqual(unscramble3(model, ["cat"]), ["cat"])
        with self.assertRaises(ValueError):
            unscramble3(model, list("abcdefghijk"))

    def test_with_no_triples_counted_it_agrees_with_the_two_word_search(self):
        model = _model(1.0, count=False)
        for bag in (["sat", "the", "cat"], ["home", "ran", "dog", "the", "fast"], ["a", "big", "cat", "ran"]):
            self.assertEqual(model.total(unscramble3(model, bag)), model.total(unscramble(model.bigram, bag)))


class ResultLog(unittest.TestCase):
    def test_logged_rows_are_consistent(self):
        if not LOG.exists():
            self.skipTest("no order_v3 results logged yet")
        rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line][-5:]
        by = {row["condition"]: row for row in rows}
        v2 = [json.loads(line) for line in (ROOT / "benchmarks" / "order_v2_results.jsonl").read_text().splitlines() if line]
        self.assertEqual(by["two-word table + thesaurus"]["correct"], v2[-1]["correct"])
        for row in rows:
            self.assertEqual(row["n"], 1423)
            self.assertIn(row["kind"], {"result", "ceiling"})
        results = [r for r in rows if r["kind"] == "result"]
        ceilings = [r for r in rows if r["kind"] == "ceiling"]
        self.assertEqual((len(results), len(ceilings)), (3, 2))
        self.assertTrue(all("oracle" in c["note"] for c in ceilings))
        self.assertGreater(min(c["exact"] for c in ceilings), max(r["exact"] for r in results))


if __name__ == "__main__":
    unittest.main()
