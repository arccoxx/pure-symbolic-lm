"""Definition to word: the frozen set, the ranker, and the logged run."""

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "define"
LOG = ROOT / "benchmarks" / "define_v1_results.jsonl"

try:
    import numpy as np
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


class FrozenSet(unittest.TestCase):
    def test_sha256_shape_and_no_query_names_its_word(self):
        from pslm.order.table import tokenize

        manifest = json.loads((DATA / "define_v1_manifest.json").read_text())
        raw = (DATA / "define_v1.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest["sha256"])
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
        self.assertEqual(len(rows), manifest["candidates"])
        self.assertEqual(len({row["word"] for row in rows}), len(rows))
        self.assertEqual(sum(row["split"] == "dev" for row in rows), manifest["dev"])
        self.assertEqual(sum(row["split"] == "test" for row in rows), manifest["test"])
        for row in rows:
            self.assertIn(row["split"], {"dev", "test"})
            self.assertTrue(row["word"].isalpha() and len(row["word"]) >= 3)
            self.assertNotIn(row["word"], tokenize(row["query"]))
        self.assertEqual(manifest["query_source"], "oewn2024")
        self.assertNotIn("oewn2024", manifest["knowledge"])


@unittest.skipUnless(HAVE_SCIPY, "numpy and scipy are needed for the ranker")
class Ranking(unittest.TestCase):
    def setUp(self):
        from pslm.bench import define_v1

        self.d = define_v1
        self.words = ["river", "bank", "music", "tennis"]
        self.bags = [Counter(t.split()) for t in (
            "large stream of water flowing to the sea",
            "land beside water or a place that keeps money",
            "art of sound in time with melody and rhythm",
            "game with rackets and a ball over a net",
        )]
        self.ranker = define_v1.Ranker(self.words, self.bags)

    def test_stem_folds_endings_but_keeps_short_words(self):
        stem = self.d.stem
        self.assertEqual([stem(w) for w in ("consuming", "liquids", "played", "quickly", "parties", "boxes")],
                         ["consum", "liquid", "play", "quick", "party", "box"])
        self.assertEqual([stem(w) for w in ("is", "bus", "red", "sing")], ["is", "bus", "red", "sing"])
        self.assertEqual(self.d.terms("Consuming liquids!", True), ["consum", "liquid"])

    def test_overlap_ranks_the_right_candidate_first(self):
        for query, want in (("a natural stream of water", "river"), ("a game played with a ball and rackets", "tennis"),
                            ("sound arranged in time", "music"), ("where money is kept", "bank")):
            scores = self.ranker.scores(Counter(query.split()))
            self.assertEqual(self.words[int(np.argmax(scores))], want, query)

    def test_rare_words_count_for_more_than_common_ones(self):
        # "water" is in two entries, "sea" in one: "sea" must pull harder toward river.
        water = self.ranker.scores(Counter(["water"]))
        sea = self.ranker.scores(Counter(["sea"]))
        self.assertGreater(sea[0], water[0])
        self.assertEqual(self.ranker.scores(Counter(["zebra"])).tolist(), [0.0, 0.0, 0.0, 0.0])

    def test_evaluate_gives_the_worst_rank_among_ties_and_last_place_for_no_match(self):
        rows = [{"query": "stream of water", "word": "river"}, {"query": "zebra", "word": "bank"},
                {"query": "sound", "word": "music"}, {"query": "ball", "word": "tennis"}]
        score = lambda text: self.ranker.scores(Counter(text.split()))  # noqa: E731
        result = self.d.evaluate(rows, [0, 1, 2, 3], score)
        self.assertEqual(result["ranks"], [1, 4, 1, 1])
        self.assertEqual(result["top1_correct"], 3)
        self.assertAlmostEqual(result["mrr"], (1 + 0.25 + 1 + 1) / 4)
        flat = self.d.evaluate(rows, [0], lambda text: np.ones(4))
        self.assertEqual(flat["ranks"], [4])


class ResultLog(unittest.TestCase):
    def test_logged_rows_are_consistent(self):
        if not LOG.exists():
            self.skipTest("no define_v1 results logged yet")
        rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line][-8:]
        manifest = json.loads((DATA / "define_v1_manifest.json").read_text())
        self.assertEqual(sum(row["chosen_on_dev"] for row in rows), 1)
        chosen = next(row for row in rows if row["chosen_on_dev"])
        self.assertEqual(chosen["dev_top1"], max(row["dev_top1"] for row in rows))
        for row in rows:
            self.assertEqual(row["define_sha256"], manifest["sha256"])
            self.assertEqual((row["n"], row["dev_n"], row["candidates"]), (manifest["test"], manifest["dev"], manifest["candidates"]))
            self.assertGreater(row["top1"], 100 * row["chance_top1"])
            self.assertNotIn("oewn2024", row["settings"]["dicts"])


if __name__ == "__main__":
    unittest.main()
