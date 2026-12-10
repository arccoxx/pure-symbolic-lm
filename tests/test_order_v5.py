"""Induced word classes."""

import json
import unittest
from pathlib import Path

from pslm.order.table import END, START, BigramTable

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "benchmarks" / "order_v5_results.jsonl"

try:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


@unittest.skipUnless(HAVE_SCIPY, "numpy and scipy are needed to induce classes")
class Induction(unittest.TestCase):
    def setUp(self):
        from pslm.bench import order_v4, order_v5

        self.v4, self.v5 = order_v4, order_v5
        animals, verbs = ["cat", "dog", "fox", "hen"], ["sat", "ran", "hid", "ate"]
        self.phrases = [f"the {a} {v} down" for a in animals for v in verbs] * 6
        self.phrases += [f"the {a} {v} up" for a in animals for v in verbs] * 2
        self.table = BigramTable.from_phrases(self.phrases)
        self.saved = (order_v4.MIN_COUNT, order_v5.OWN_CLASS)
        order_v4.MIN_COUNT, order_v5.OWN_CLASS = 5, 1

    def tearDown(self):
        self.v4.MIN_COUNT, self.v5.OWN_CLASS = self.saved

    def test_words_used_alike_share_a_class_and_runs_repeat(self):
        classes = self.v5.induce_classes(self.table, 3)
        self.assertEqual(classes, self.v5.induce_classes(self.table, 3))
        self.assertEqual(classes["the"], "the")                      # the most frequent word keeps its own class
        self.assertEqual((classes[START], classes[END]), (START, END))
        self.assertEqual(len({classes[w] for w in ("cat", "dog", "fox", "hen")}), 1)
        self.assertEqual(len({classes[w] for w in ("sat", "ran", "hid", "ate")}), 1)
        self.assertNotEqual(classes["cat"], classes["sat"])

    def test_class_model_generalises_to_an_unseen_triple(self):
        classes = {"the": "the", START: START, END: END, "down": "P", "up": "P",
                   **{w: "N" for w in ("cat", "dog", "fox", "hen", "owl")},
                   **{w: "V" for w in ("sat", "ran", "hid", "ate")}}
        table = BigramTable.from_phrases(self.phrases + ["an owl flew"])
        model = self.v5.ClassModel(classes, table)
        for phrase in self.phrases:
            model.add(phrase.split())
        # "the owl sat" never occurs, but article-noun-verb does.
        self.assertGreater(model.prob("the", "owl", "sat"), 10 * model.prob("the", "owl", "the"))
        self.assertEqual(model.of("zebra"), self.v5.RARE)
        self.assertTrue(0.0 < model.prob("the", "zebra", "sat") <= 1.0)

    def test_mix_zero_is_the_plain_three_word_model(self):
        from pslm.order.trigram import TrigramModel

        vocabulary = {w for p in self.phrases for w in p.split()} | {START, END}
        base = TrigramModel(self.table, 4.0)
        for phrase in self.phrases:
            base.add(phrase.split(), vocabulary)
        classes = self.v5.induce_classes(self.table, 3)
        model = self.v5.ClassModel(classes, self.table)
        mixed = self.v5.ClassMixModel(base, model, 0.0)
        for triple in (("the", "cat", "sat"), ("cat", "sat", "down"), ("down", "cat", "the")):
            self.assertAlmostEqual(mixed.prob(*triple), base.prob(*triple))


class ResultLog(unittest.TestCase):
    def test_logged_rows_are_consistent(self):
        if not LOG.exists():
            self.skipTest("no order_v5 results logged yet")
        rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line][-2:]
        v4 = [json.loads(line) for line in (ROOT / "benchmarks" / "order_v4_results.jsonl").read_text().splitlines() if line]
        chosen = [r for r in v4 if r["chosen_on_dev"]][-1]
        self.assertEqual(rows[0]["correct"], chosen["correct"])
        best = max(rows[1]["dev"]["grid"], key=lambda g: g["dev_exact"])
        self.assertEqual((rows[1]["classes"], rows[1]["mix"]), (best["classes"], best["mix"]))
        pair = rows[1]["paired_against_without_classes"]
        self.assertEqual(rows[1]["correct"] - rows[0]["correct"], pair["gained"] - pair["lost"])


if __name__ == "__main__":
    unittest.main()
