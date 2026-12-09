"""Word-order recovery: the frozen split, the table, the exact search, and the logged run."""

import hashlib
import itertools
import json
import unittest
from pathlib import Path

from pslm.bench.order_v1 import distinct_orders, load, pair_recall, run, score
from pslm.order.table import END, START, BigramTable, explain, tokenize, unscramble

ROOT = Path(__file__).resolve().parents[1]
ORDER = ROOT / "data" / "order"
LOG = ROOT / "benchmarks" / "order_v1_results.jsonl"


class FrozenSplit(unittest.TestCase):
    def test_sha256_and_no_overlap(self):
        manifest = json.loads((ORDER / "order_v1_manifest.json").read_text())
        for name in ("train", "heldout"):
            digest = hashlib.sha256((ORDER / f"order_v1_{name}.jsonl").read_bytes()).hexdigest()
            self.assertEqual(digest, manifest[f"{name}_sha256"])
        train = {row["phrase"] for row in load("train")}
        held = {row["phrase"] for row in load("heldout")}
        self.assertEqual(train & held, set())
        self.assertEqual(len(train) + len(held), manifest["phrases"])
        for row in load("heldout"):
            words = row["phrase"].split()
            self.assertEqual(len(words), row["words"])
            self.assertTrue(3 <= len(words) <= 8)
            self.assertEqual(tokenize(row["phrase"]), words)
            self.assertIn(row["source"], {"descriptions", "webster"})


class Table(unittest.TestCase):
    def setUp(self):
        self.table = BigramTable.from_phrases(
            ["the cat sat", "the cat ran", "a dog sat", "the dog ran home", "a cat sat down"]
        )

    def test_counts(self):
        self.assertEqual(self.table.count(START, "the"), 3)
        self.assertEqual(self.table.count("the", "cat"), 2)
        self.assertEqual(self.table.count("sat", END), 2)
        self.assertEqual(self.table.count("cat", "the"), 0)
        self.assertEqual(self.table.phrases, 5)
        self.assertGreater(self.table.score("the", "cat"), self.table.score("cat", "the"))
        self.assertIsInstance(self.table.score("zebra", "quux"), int)

    def test_unscramble_ignores_input_order(self):
        for perm in itertools.permutations(["sat", "the", "cat"]):
            self.assertEqual(unscramble(self.table, list(perm)), ["the", "cat", "sat"])
        self.assertEqual(unscramble(self.table, ["home", "ran", "dog", "the"]), ["the", "dog", "ran", "home"])
        self.assertEqual(unscramble(self.table, []), [])
        self.assertEqual(unscramble(self.table, ["cat"]), ["cat"])

    def test_search_is_exact(self):
        """The dynamic program must match brute force over every ordering."""
        def total(order):
            chain = [START] + list(order) + [END]
            return sum(self.table.score(a, b) for a, b in zip(chain, chain[1:]))

        for bag in (["the", "cat", "sat", "down", "a"], ["dog", "ran", "home", "the", "cat", "sat"], ["x", "y", "the", "the"]):
            best = max(total(p) for p in itertools.permutations(bag))
            self.assertEqual(total(unscramble(self.table, bag)), best, bag)

    def test_repeated_words_and_length_limit(self):
        answer = unscramble(self.table, ["the", "the", "cat", "dog"])
        self.assertEqual(sorted(answer), ["cat", "dog", "the", "the"])
        with self.assertRaises(ValueError):
            unscramble(self.table, list("abcdefghijk"))

    def test_explain_gives_the_count_behind_each_pair(self):
        pairs = explain(self.table, ["the", "cat", "sat"])
        self.assertEqual([(p["left"], p["right"], p["count"]) for p in pairs],
                         [(START, "the", 3), ("the", "cat", 2), ("cat", "sat", 2), ("sat", END, 2)])


class Scoring(unittest.TestCase):
    def test_pair_recall_and_distinct_orders(self):
        self.assertEqual(pair_recall(["a", "b", "c"], ["a", "b", "c"]), 1.0)
        self.assertEqual(pair_recall(["a", "b", "c"], ["c", "b", "a"]), 0.0)
        self.assertEqual(pair_recall(["a", "b", "c"], ["a", "c", "b"]), 0.25)
        self.assertEqual(distinct_orders(["a", "b", "c"]), 6)
        self.assertEqual(distinct_orders(["a", "a", "b"]), 3)

    def test_score_blocks(self):
        rows = [{"phrase": "a b c", "source": "descriptions", "words": 3},
                {"phrase": "d e f g", "source": "webster", "words": 4}]
        report = score(rows, [["a", "b", "c"], ["g", "f", "e", "d"]])
        self.assertEqual((report["correct"], report["n"], report["exact"]), (1, 2, 0.5))
        self.assertEqual(report["by_source"]["descriptions"]["exact"], 1.0)
        self.assertEqual(report["by_words"]["4"]["exact"], 0.0)
        self.assertEqual(report["pairs"], 0.5)


class ResultLog(unittest.TestCase):
    def test_logged_run_reproduces(self):
        if not LOG.exists():
            self.skipTest("no order_v1 results logged yet")
        logged = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line]
        fresh = {r["method"]: r for r in run()}
        last = {r["method"]: r for r in logged[-3:]}
        self.assertEqual(last["bigram_table"]["correct"], fresh["bigram_table"]["correct"])
        self.assertEqual(last["alphabetical"]["correct"], fresh["alphabetical"]["correct"])
        self.assertAlmostEqual(last["random_expected"]["exact"], fresh["random_expected"]["exact"])
        self.assertGreater(fresh["bigram_table"]["exact"], 4 * fresh["alphabetical"]["exact"])


if __name__ == "__main__":
    unittest.main()
