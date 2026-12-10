"""The streaming Wiktionary parser and its registry entry."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pslm.refs import load_registry
from pslm.refs.registry import STREAM_PARSERS, Source, fetch, normalised_path, parse_wiktextract_jsonl

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "benchmarks" / "order_v6_results.jsonl"

ENTRIES = [
    {"word": "Bank", "pos": "noun", "synonyms": [{"word": "shore"}], "senses": [
        {"glosses": ["An institution.", "An institution where one can place money."], "tags": ["countable"],
         "synonyms": [{"word": "Banking House"}],
         "examples": [{"type": "example", "text": "I went to the  bank."},
                      {"type": "quotation", "text": "A long quotation from a published novel."}]},
        {"glosses": ["plural of banc"], "tags": ["form-of", "plural"]}]},
    {"word": "bank", "pos": "verb", "senses": [{"glosses": ["To deposit money."]},
                                              {"glosses": ["To deposit money."]}]},
    {"word": "banks", "pos": "noun", "senses": [{"glosses": ["plural of bank"], "tags": ["form-of"]}]},
    {"word": "London", "pos": "name", "senses": [{"glosses": ["The capital of England."]}]},
    {"word": "kick the bucket", "pos": "verb", "senses": [{"glosses": ["To die."], "tags": ["idiomatic"]}]},
    {"word": "a stitch in time saves nine", "pos": "proverb", "senses": [{"glosses": ["Act early."]}]},
    {"word": "red car", "pos": "noun", "senses": [{"glosses": ["A car that is red."]}]},
    {"word": "NASA", "pos": "noun", "senses": [{"glosses": ["Initialism of an agency."], "tags": ["initialism"]}]},
    {"word": "x²", "pos": "noun", "senses": [{"glosses": ["A symbol."]}]},
]


def _write(path: Path) -> bytes:
    raw = ("\n".join(json.dumps(e) for e in ENTRIES) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return raw


class Parser(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "wikt.jsonl"
        self.raw = _write(self.path)
        self.out = parse_wiktextract_jsonl(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_definitions_merge_across_parts_of_speech(self):
        rows = {row["w"]: row for row in self.out["dictionary"]}
        self.assertEqual(rows["bank"]["defs"], ["An institution where one can place money.", "To deposit money."])
        self.assertEqual(rows["bank"]["pos"], ["noun", "verb"])
        self.assertEqual(set(rows), {"bank", "kick the bucket", "a stitch in time saves nine", "red car"})

    def test_names_forms_abbreviations_and_symbols_are_dropped(self):
        words = {row["w"] for row in self.out["dictionary"]}
        for gone in ("banks", "london", "nasa", "x²"):
            self.assertNotIn(gone, words)

    def test_synonyms_examples_and_idioms(self):
        self.assertEqual(self.out["thesaurus"], [{"w": "bank", "syn": ["shore", "banking house"]}])
        self.assertEqual(self.out["examples"], [{"p": "I went to the bank."}])
        self.assertNotIn("quotation", json.dumps(self.out))
        self.assertEqual(self.out["idioms"], [{"p": "a stitch in time saves nine"}, {"p": "kick the bucket"}])

    def test_fetch_streams_checks_sha256_and_writes_every_kind(self):
        kinds = ("dictionary", "thesaurus", "examples", "idioms")
        good = Source("w", kinds, "ok", "https://e", hashlib.sha256(self.raw).hexdigest(), "wiktextract_jsonl")
        counts = fetch(good, root=Path(self.tmp.name), raw_from=self.path)
        self.assertEqual(counts, {"dictionary": 4, "thesaurus": 1, "examples": 1, "idioms": 2})
        for kind in kinds:
            self.assertTrue(normalised_path(good, kind, Path(self.tmp.name)).is_file())
        bad = Source("w", kinds, "ok", "https://e", "0" * 64, "wiktextract_jsonl")
        with self.assertRaises(ValueError):
            fetch(bad, root=Path(self.tmp.name), raw_from=self.path)


class RegistryEntry(unittest.TestCase):
    def test_wiktionary_is_registered_as_a_streamed_source(self):
        source = {s.name: s for s in load_registry()}["wiktionary_en"]
        self.assertIn(source.parser, STREAM_PARSERS)
        self.assertEqual(set(source.kinds), {"dictionary", "thesaurus", "examples", "idioms"})
        self.assertIn("CC BY-SA", source.licence)
        self.assertEqual(sum("dictionary" in s.kinds for s in load_registry()), 3)
        self.assertEqual(sum("thesaurus" in s.kinds for s in load_registry()), 4)


class ResultLog(unittest.TestCase):
    def test_logged_rows_are_consistent(self):
        if not LOG.exists():
            self.skipTest("no order_v6 results logged yet")
        rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line][-2:]
        v5 = [json.loads(line) for line in (ROOT / "benchmarks" / "order_v5_results.jsonl").read_text().splitlines() if line]
        self.assertEqual(rows[0]["correct"], v5[-1]["correct"])
        pair = rows[1]["paired_against_round_five_text"]
        self.assertEqual(rows[1]["correct"] - rows[0]["correct"], pair["gained"] - pair["lost"])
        self.assertGreater(rows[1]["train_phrases"], 2 * rows[0]["train_phrases"])


if __name__ == "__main__":
    unittest.main()
