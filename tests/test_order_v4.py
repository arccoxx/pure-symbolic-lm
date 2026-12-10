"""Related-word sources for word order: ConceptNet as a reference source, and count-based neighbours."""

import json
import unittest
from pathlib import Path

from pslm.order.table import BigramTable
from pslm.refs import References, load_registry

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "benchmarks" / "order_v4_results.jsonl"

try:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


class ConceptNetSource(unittest.TestCase):
    def test_registered_and_readable(self):
        names = {s.name: s for s in load_registry()}
        self.assertIn("conceptnet_top5k", names)
        self.assertTrue(names["conceptnet_top5k"].is_local)
        refs = References(only=("conceptnet_top5k",))
        related = refs.synonyms("dog")
        self.assertIn("animal", related)
        self.assertTrue(all(votes == 1 for votes in related.values()))
        # Links were written in both directions.
        self.assertIn("dog", refs.synonyms("animal"))

    def test_three_thesauri_can_vote(self):
        self.assertGreaterEqual(sum("thesaurus" in s.kinds for s in load_registry()), 3)


@unittest.skipUnless(HAVE_SCIPY, "numpy and scipy are needed for the count-based neighbours")
class Neighbours(unittest.TestCase):
    def test_words_used_in_the_same_positions_are_neighbours(self):
        from pslm.bench import order_v4

        animals, verbs = ["cat", "dog", "fox", "hen"], ["sat", "ran", "hid", "ate"]
        phrases = [f"the {a} {v} down" for a in animals for v in verbs] * 6
        phrases += [f"a red {thing} fell" for thing in ("box", "cup", "hat")] * 8
        table = BigramTable.from_phrases(phrases)
        old = (order_v4.MIN_COUNT, order_v4.NEIGHBOURS)
        order_v4.MIN_COUNT, order_v4.NEIGHBOURS = 5, 3
        try:
            near = order_v4.neighbours(table, {"cat", "sat", "box", "unseenword"})
        finally:
            order_v4.MIN_COUNT, order_v4.NEIGHBOURS = old
        self.assertEqual(set(near["cat"]), {"dog", "fox", "hen"})
        self.assertEqual(set(near["sat"]), {"ran", "hid", "ate"})
        self.assertTrue(set(near["box"]) >= {"cup", "hat"})
        self.assertNotIn("cat", near["cat"])
        self.assertNotIn("unseenword", near)


class ResultLog(unittest.TestCase):
    def test_logged_rows_are_consistent(self):
        if not LOG.exists():
            self.skipTest("no order_v4 results logged yet")
        rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line][-7:]
        self.assertEqual(sum(row["chosen_on_dev"] for row in rows), 1)
        chosen = next(row for row in rows if row["chosen_on_dev"])
        self.assertEqual(chosen["dev_exact"], max(row["dev_exact"] for row in rows))
        v3 = [json.loads(line) for line in (ROOT / "benchmarks" / "order_v3_results.jsonl").read_text().splitlines() if line]
        moby = next(row for row in rows if row["related_words"] == "moby")
        same = [r for r in v3 if r["condition"] == "three-word mixture + thesaurus"][-1]
        self.assertEqual(moby["correct"], same["correct"])
        for row in rows:
            self.assertEqual(row["n"], 1423)


if __name__ == "__main__":
    unittest.main()
