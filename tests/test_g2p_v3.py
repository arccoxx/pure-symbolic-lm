"""The v3 spelling-to-sound set, its scorer, and the aligned back-off baseline."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pslm.baselines.aligned_backoff import AlignedBackoff
from pslm.bench.cmu_map import load_cmudict_all
from pslm.bench.g2p_v3 import load_rows, score_predictions, wilson

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / "data" / "heldout"
LOG = ROOT / "benchmarks" / "g2p_v3_results.jsonl"
EARLIER = (
    "data/heldout/heldout.jsonl",
    "data/heldout/heldout_v2.jsonl",
    "data/train/train.jsonl",
    "data/train/train_v2.jsonl",
    "data/train/cybernetic_train.jsonl",
    "data/stress/stress.jsonl",
)


def _sha() -> str:
    return hashlib.sha256((HELD / "g2p_v3.jsonl").read_bytes()).hexdigest()


class FrozenSet(unittest.TestCase):
    def test_sha256_matches_the_recorded_digest(self):
        recorded = (HELD / "g2p_v3.sha256").read_text().split()[0]
        self.assertEqual(_sha(), recorded)
        manifest = json.loads((HELD / "g2p_v3_manifest.json").read_text())
        self.assertEqual(manifest["g2p_v3_sha256"], recorded)

    def test_shape(self):
        rows = load_rows()
        self.assertEqual(len(rows), 5000)
        self.assertEqual(len({row["input"] for row in rows}), 5000)
        for name in ("common", "random"):
            self.assertEqual(sum(row["stratum"] == name for row in rows), 2500)
        for row in rows:
            self.assertEqual(row["task"], "spelling-to-sound")
            self.assertEqual(row["gold"], row["golds"][0])
            self.assertTrue(row["input"].isalpha() and row["input"].islower())
            for gold in row["golds"]:
                self.assertTrue(gold)
                self.assertNotIn("#", gold)

    def test_no_word_from_an_earlier_file(self):
        seen = set()
        for name in EARLIER:
            for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
                if line:
                    seen.add(json.loads(line)["input"].strip().lower())
        overlap = seen & {row["input"] for row in load_rows()}
        self.assertEqual(overlap, set())


class Scoring(unittest.TestCase):
    ROWS = [
        {"input": "cat", "golds": ["K AE T"], "stratum": "common"},
        {"input": "read", "golds": ["R EH D", "R IY D"], "stratum": "common"},
        {"input": "zaragoza", "golds": ["Z AA R AA G OW Z AX"], "stratum": "random"},
        {"input": "dog", "golds": ["D AO G"], "stratum": "random"},
    ]

    def test_any_listed_pronunciation_counts_and_abstention_is_separate(self):
        report = score_predictions(self.ROWS, ["K AE T", "R IY D", "unknown", "D AA G"])
        self.assertEqual(report["n"], 4)
        self.assertEqual(report["correct"], 2)
        self.assertEqual(report["exact"], 0.5)
        self.assertEqual(report["answered"], 3)
        self.assertAlmostEqual(report["exact_when_answered"], 2 / 3)
        self.assertEqual(report["by_stratum"]["common"]["exact"], 1.0)
        self.assertEqual(report["by_stratum"]["random"]["exact"], 0.0)
        # One of three phonemes wrong on "dog", nothing for the abstention.
        self.assertAlmostEqual(report["partial"], (1 + 1 + 0 + 2 / 3) / 4)
        self.assertEqual(report["by_length"]["2-4"]["n"], 3)
        self.assertEqual(report["by_length"]["7-8"]["n"], 1)

    def test_length_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            score_predictions(self.ROWS, ["K AE T"])

    def test_wilson_interval(self):
        low, high = wilson(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=3)
        self.assertAlmostEqual(high, 0.5962, places=3)
        self.assertEqual(wilson(0, 0), (0.0, 0.0))
        low, high = wilson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)


class CmudictLoader(unittest.TestCase):
    def test_comments_are_stripped_and_alternates_kept(self):
        text = (
            ";;; header\n"
            "aalborg AO1 L B AO0 R G # place, danish\n"
            "aalborg(2) AA1 L B AO0 R G\n"
            "read R EH1 D\n"
            "read(2) R IY1 D\n"
            "'bout B AW1 T\n"
            "sing S IH1 NG\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cmudict.dict"
            path.write_text(text, encoding="utf-8")
            lexicon = load_cmudict_all(path)
        self.assertEqual(lexicon["aalborg"], ["AO L B AO R G", "AA L B AO R G"])
        self.assertEqual(lexicon["read"], ["R EH D", "R IY D"])
        self.assertEqual(lexicon["sing"], ["S IH NX"])
        self.assertNotIn("'bout", lexicon)


class Baseline(unittest.TestCase):
    LEXICON = {
        "cat": "K AE T", "bat": "B AE T", "hat": "HH AE T", "mat": "M AE T", "sat": "S AE T",
        "can": "K AE N", "ban": "B AE N", "man": "M AE N", "tan": "T AE N", "fan": "F AE N",
        "box": "B AA K S", "fox": "F AA K S", "tax": "T AE K S", "max": "M AE K S",
        "bot": "B AA T", "hot": "HH AA T", "cot": "K AA T", "not": "N AA T",
        "ship": "SH IH P", "shop": "SH AA P", "shin": "SH IH N", "hip": "HH IH P", "tin": "T IH N",
    }

    def setUp(self):
        self.model = AlignedBackoff()
        self.model.fit(self.LEXICON)

    def test_alignment_gives_one_chunk_per_letter(self):
        self.assertEqual(self.model.unalignable, 0)
        self.assertEqual(self.model.align("box", ["B", "AA", "K", "S"]), ["B", "AA", "K S"])
        self.assertEqual(self.model.align("ship", ["SH", "IH", "P"]).count(""), 1)
        # Seven phonemes cannot come from three letters at two per letter.
        self.assertIsNone(self.model.align("abc", list("ABCDEFG")))

    def test_unseen_words_built_from_seen_patterns(self):
        self.assertEqual(self.model.predict("spelling-to-sound", "fat"), "F AE T")
        self.assertEqual(self.model.predict("spelling-to-sound", "fax"), "F AE K S")
        self.assertEqual(self.model.predict("spelling-to-sound", "shot"), "SH AA T")

    def test_training_words_are_reproduced_and_runs_are_identical(self):
        for word, pron in self.LEXICON.items():
            self.assertEqual(self.model.predict("spelling-to-sound", word), pron)
        again = AlignedBackoff()
        again.fit(dict(reversed(list(self.LEXICON.items()))))
        self.assertEqual(again.tables, self.model.tables)

    def test_unseen_letter_abstains_and_other_tasks_are_unknown(self):
        self.assertEqual(self.model.predict("spelling-to-sound", "zzz"), "unknown")
        self.assertEqual(self.model.predict("ontology", "cat IsA"), "unknown")

    def test_trace_names_the_window_and_count(self):
        steps = self.model.trace("cat")
        self.assertEqual([step["letter"] for step in steps], ["c", "a", "t"])
        self.assertTrue(all(step["count"] >= 1 and "|" in step["window"] for step in steps))


class ResultLog(unittest.TestCase):
    def test_logged_rows_match_the_frozen_set_and_symbolic_reproduces(self):
        if not LOG.exists():
            self.skipTest("no v3 results logged yet")
        logged = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line]
        self.assertTrue(logged)
        for row in logged:
            self.assertEqual(row["g2p_v3_sha256"], _sha())
            self.assertEqual(row["n"], 5000)
        from pslm.core.engine import Engine

        engine = Engine()
        rows = load_rows()
        outputs = [engine.answer("spelling-to-sound", row["input"])["output"] for row in rows]
        fresh = score_predictions(rows, outputs)
        symbolic = [row for row in logged if row["mode"] == "symbolic"][-1]
        self.assertEqual(symbolic["correct"], fresh["correct"])
        self.assertEqual(symbolic["answered"], fresh["answered"])


if __name__ == "__main__":
    unittest.main()
