"""The counted next-word model."""

import json
import math
import random
import unittest
from pathlib import Path

from pslm.lm import BOS, EOS, UNK, WordModel

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "benchmarks" / "lm_v1_results.jsonl"
TEXT = [s.split() for s in [
    "the cat sat on the mat", "the dog sat on the rug", "a cat ran home", "the cat ran home",
    "a dog sat down", "the big dog ran",
] * 3 + ["zebra once"]]


class Estimate(unittest.TestCase):
    def test_probabilities_sum_to_one_for_any_history_order_and_caution(self):
        for order in (1, 2, 3, 4):
            for caution in (1.0, 4.0):
                model = WordModel(order, caution=caution)
                model.fit(TEXT)
                for history in ([BOS] * (order - 1), model.ids("the cat".split()), model.ids("mat zebra".split()),
                                model.ids("sat on the".split()), []):
                    total = sum(model.prob(history, w)[0] for w in range(1, len(model.words)))
                    self.assertAlmostEqual(total, 1.0, places=9, msg=f"{order} {caution} {history}")

    def test_rare_words_become_unknown(self):
        model = WordModel(3)
        model.fit(TEXT)
        self.assertNotIn("zebra", model.index)
        self.assertEqual(model.ids(["zebra", "cat"]), [UNK, model.index["cat"]])
        keep = WordModel(3, min_count=1)
        keep.fit(TEXT)
        self.assertIn("zebra", keep.index)

    def test_longer_history_is_used_when_seen_and_lowers_surprise(self):
        two, three = WordModel(2), WordModel(3)
        two.fit(TEXT)
        three.fit(TEXT)
        seen = "the cat sat on the mat".split()
        self.assertLess(three.bits(seen), two.bits(seen))
        rows = three.explain(seen)
        self.assertEqual([r["word"] for r in rows], seen + ["</s>"])
        self.assertTrue(all(r["history_used"] == 2 for r in rows))
        self.assertAlmostEqual(sum(r["bits"] for r in rows), three.bits(seen), places=1)
        odd = three.explain("mat the".split())
        self.assertLess(odd[1]["history_used"], 2)

    def test_caution_leans_toward_the_shorter_history(self):
        # Each three-word model is compared with the two-word model of the same caution,
        # because that is exactly the estimate it backs off to.
        gaps = {}
        for caution in (1.0, 50.0):
            three, two = WordModel(3, caution=caution), WordModel(2, caution=caution)
            three.fit(TEXT)
            two.fit(TEXT)
            history, word = three.ids("the cat".split()), three.index["sat"]
            gaps[caution] = abs(three.prob(history, word)[0] - two.prob(history[-1:], word)[0])
        self.assertGreater(gaps[1.0], 0.01)
        self.assertLess(gaps[50.0], gaps[1.0] / 3)
        with self.assertRaises(ValueError):
            WordModel(3, caution=0)
        with self.assertRaises(ValueError):
            WordModel(0)

    def test_training_order_does_not_matter(self):
        a, b = WordModel(3), WordModel(3)
        a.fit(TEXT)
        b.fit(list(reversed(TEXT)))
        self.assertEqual(a.count, b.count)
        self.assertEqual(a.context, b.context)
        self.assertEqual((a.tokens, a.sentences), (sum(len(s) + 1 for s in TEXT), len(TEXT)))


class Generation(unittest.TestCase):
    def setUp(self):
        self.model = WordModel(3)
        self.model.fit(TEXT)

    def test_same_seed_same_text_and_only_known_words(self):
        first = self.model.sample(random.Random(7), ["the"])
        self.assertEqual(first, self.model.sample(random.Random(7), ["the"]))
        self.assertEqual(first[0], "the")
        self.assertTrue(all(w in self.model.index for w in first))
        self.assertNotIn("<unk>", first)
        self.assertLessEqual(len(self.model.sample(random.Random(1), (), max_words=4)), 4)

    def test_sampled_pairs_were_seen_in_training(self):
        seen = {(a, b) for s in TEXT for a, b in zip(s, s[1:])}
        rng = random.Random(3)
        for _ in range(40):
            text = self.model.sample(rng, ())
            for pair in zip(text, text[1:]):
                self.assertIn(pair, seen)

    def test_next_distribution_matches_prob(self):
        history = [BOS, BOS] + self.model.ids(["the", "cat"])
        options = dict(self.model.next_distribution(history))
        self.assertEqual(set(options), {self.model.index["sat"], self.model.index["ran"]})
        for word, value in options.items():
            self.assertEqual(value, self.model.prob(history, word)[0])
        self.assertNotIn(BOS, options)


class ResultLog(unittest.TestCase):
    def test_logged_rows_are_consistent(self):
        if not LOG.exists():
            self.skipTest("no lm_v1 results logged yet")
        rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line][-13:]
        self.assertEqual(sum(row["chosen_on_dev"] for row in rows), 1)
        chosen = next(row for row in rows if row["chosen_on_dev"])
        self.assertEqual(chosen["dev_bits_per_word"], min(row["dev_bits_per_word"] for row in rows))
        unigram = next(row for row in rows if row["order"] == 1)
        for part in ("examples", "definitions"):
            self.assertLess(chosen[part]["bits_per_word"], unigram[part]["bits_per_word"])
            self.assertAlmostEqual(chosen[part]["perplexity"], 2 ** chosen[part]["bits_per_word"], places=6)
        self.assertLess(unigram["examples"]["bits_per_word"], math.log2(unigram["vocabulary"]))


if __name__ == "__main__":
    unittest.main()
