"""The weighted spelling-to-sound transducer."""

import itertools
import math
import unittest

from pslm.g2p.joint import BOS, EOS, JointTransducer

LEXICON = {
    "cat": "K AE T", "bat": "B AE T", "hat": "HH AE T", "mat": "M AE T", "sat": "S AE T",
    "can": "K AE N", "ban": "B AE N", "man": "M AE N", "tan": "T AE N", "fan": "F AE N",
    "box": "B AA K S", "fox": "F AA K S", "tax": "T AE K S", "max": "M AE K S",
    "bot": "B AA T", "hot": "HH AA T", "cot": "K AA T", "not": "N AA T",
    "ship": "SH IH P", "shop": "SH AA P", "shin": "SH IH N", "hip": "HH IH P", "tin": "T IH N",
    "city": "S IH T IY", "cent": "S EH N T", "cell": "S EH L", "call": "K AO L", "cold": "K OW L D",
}


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = JointTransducer(order=4)
        cls.model.fit(LEXICON)

    def test_labels_pair_a_letter_with_its_sounds(self):
        self.assertEqual(self.model.unalignable, 0)
        self.assertEqual(self.model.trained_words, len(LEXICON))
        self.assertIn("x|K S", self.model.index)
        self.assertIn("c|K", self.model.index)
        self.assertIn("c|S", self.model.index)
        for letter, labels in self.model.by_letter.items():
            for label in labels:
                self.assertTrue(self.model.labels[label].startswith(letter + "|"))

    def test_training_words_come_back_and_runs_are_identical(self):
        for word, pron in LEXICON.items():
            self.assertEqual(self.model.predict("spelling-to-sound", word), pron, word)
        again = JointTransducer(order=4)
        again.fit(dict(reversed(list(LEXICON.items()))))
        self.assertEqual(again.count, self.model.count)
        self.assertEqual(again.labels, self.model.labels)

    def test_unseen_words_from_seen_patterns(self):
        self.assertEqual(self.model.predict("spelling-to-sound", "fat"), "F AE T")
        self.assertEqual(self.model.predict("spelling-to-sound", "fax"), "F AE K S")
        self.assertEqual(self.model.predict("spelling-to-sound", "shot"), "SH AA T")

    def test_abstains_on_an_unseen_letter_and_on_other_tasks(self):
        self.assertEqual(self.model.predict("spelling-to-sound", "zzz"), "unknown")
        self.assertEqual(self.model.predict("ontology", "cat"), "unknown")
        self.assertEqual(self.model.predict("spelling-to-sound", ""), "unknown")
        self.assertEqual(self.model.explain("zzz"), [])


class Estimate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = JointTransducer(order=3)
        cls.model.fit(LEXICON)

    def test_probabilities_sum_to_one_for_seen_and_unseen_histories(self):
        labels = range(1, len(self.model.labels))          # every label except the start marker
        c_k, a_ae = self.model.index["c|K"], self.model.index["a|AE"]
        for history in ((BOS, BOS), (BOS, c_k), (c_k, a_ae), (a_ae, c_k)):
            total = sum(self.model.prob(history, label)[0] for label in labels)
            self.assertAlmostEqual(total, 1.0, places=2, msg=str(history))

    def test_longer_history_is_used_when_it_was_seen(self):
        c_k, a_ae, t_t = (self.model.index[name] for name in ("c|K", "a|AE", "t|T"))
        value, used = self.model.prob((c_k, a_ae), t_t)
        self.assertEqual(used, 2)
        self.assertGreater(value, 0.2)
        _value, used = self.model.prob((t_t, t_t), a_ae)   # "t t" never occurs
        self.assertLess(used, 2)

    def test_end_of_word_is_a_label_with_probability(self):
        t_t = self.model.index["t|T"]
        a_ae = self.model.index["a|AE"]
        self.assertGreater(self.model.prob((a_ae, t_t), EOS)[0], self.model.prob((a_ae, t_t), a_ae)[0])


class Search(unittest.TestCase):
    def test_wide_beam_finds_the_cheapest_path(self):
        model = JointTransducer(order=3, beam=10_000)
        model.fit(LEXICON)

        def cost(word, labels):
            history, total = (BOS, BOS), 0.0
            for label in list(labels) + [EOS]:
                total -= math.log2(model.prob(history, label)[0])
                history = (history + (label,))[1:]
            return total

        for word in ("cat", "city", "fox", "shot", "cant", "taxi"):
            options = [model.by_letter[ch] for ch in word]
            best = min(cost(word, path) for path in itertools.product(*options))
            found, path = model._best_path(word)
            self.assertAlmostEqual(found, best, places=9, msg=word)
            self.assertEqual(len(path), len(word))

    def test_explain_has_one_row_per_letter_and_matches_predict(self):
        model = JointTransducer(order=4)
        model.fit(LEXICON)
        rows = model.explain("Fox")
        self.assertEqual([row["letter"] for row in rows], ["f", "o", "x"])
        self.assertEqual(" ".join(row["sounds"] for row in rows if row["sounds"]), model.predict("spelling-to-sound", "fox"))
        self.assertTrue(all(row["bits"] >= 0 and -1 <= row["history_used"] <= 3 for row in rows))

    def test_order_one_ignores_history(self):
        model = JointTransducer(order=1)
        model.fit(LEXICON)
        self.assertEqual(model.predict("spelling-to-sound", "bat"), "B AE T")
        with self.assertRaises(ValueError):
            JointTransducer(order=0)


if __name__ == "__main__":
    unittest.main()
