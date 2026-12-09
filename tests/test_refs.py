"""The reference layer: registry, parsers, lookups across sources, and the leak rule."""

import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pslm.bench.order_v2 import LeakFilter, SynonymTable, is_dev
from pslm.order.table import BigramTable
from pslm.refs import References, clauses, contains_any, load_registry, normalised_path, sub_ngrams
from pslm.refs.registry import (
    KINDS, PARSERS, Source, fetch, parse_magpie_idiom_types, parse_moby_txt, parse_webster_json, parse_wn_lmf_xml_gz,
)

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "benchmarks" / "order_v2_results.jsonl"

WN_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<LexicalResource><Lexicon id="t" label="t" language="en" email="e" license="l" version="1">
<LexicalEntry id="e-big-a"><Lemma writtenForm="big" partOfSpeech="a"/><Sense id="s1" synset="ss-1"/><Sense id="s2" synset="ss-2"/></LexicalEntry>
<LexicalEntry id="e-large-a"><Lemma writtenForm="large" partOfSpeech="a"/><Sense id="s3" synset="ss-1"/></LexicalEntry>
<LexicalEntry id="e-grown-a"><Lemma writtenForm="grown" partOfSpeech="a"/><Sense id="s4" synset="ss-2"/></LexicalEntry>
<Synset id="ss-1" ili="i1" members="e-big-a e-large-a" partOfSpeech="a"><Definition>above average in size</Definition><Example>a large city</Example></Synset>
<Synset id="ss-2" ili="i2" members="e-big-a e-grown-a" partOfSpeech="a"><Definition>fully developed</Definition><Example>big boys</Example></Synset>
</Lexicon></LexicalResource>"""


class Registry(unittest.TestCase):
    def test_every_source_is_well_formed(self):
        sources = load_registry()
        self.assertGreaterEqual(len(sources), 5)
        self.assertEqual(len({s.name for s in sources}), len(sources))
        kinds_seen = set()
        for source in sources:
            self.assertTrue(source.licence)
            for kind in source.kinds:
                self.assertIn(kind, KINDS)
                kinds_seen.add(kind)
            if source.is_local:
                self.assertTrue((ROOT / source.local).is_file(), source.local)
            else:
                self.assertEqual(len(source.sha256), 64)
                self.assertIn(source.parser, PARSERS)
                self.assertTrue(source.url.startswith("https://"))
        self.assertEqual(kinds_seen, set(KINDS))
        self.assertGreaterEqual(sum("dictionary" in s.kinds for s in sources), 2)
        self.assertGreaterEqual(sum("thesaurus" in s.kinds for s in sources), 2)

    def test_bad_entries_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            for bad in (
                {"name": "x", "kinds": ["dictionary"], "licence": "", "local": "a"},
                {"name": "x", "kinds": ["recipes"], "licence": "ok", "local": "a"},
                {"name": "x", "kinds": ["dictionary"], "licence": "ok", "url": "https://e", "sha256": "0" * 64, "parser": "nope"},
                {"name": "x", "kinds": ["dictionary", "thesaurus"], "licence": "ok", "local": "a"},
            ):
                path.write_text(json.dumps({"sources": [bad]}))
                with self.assertRaises(ValueError):
                    load_registry(path)
            path.write_text(json.dumps({"sources": [{"name": "x", "kinds": ["idioms"], "licence": "ok", "local": "a"}] * 2}))
            with self.assertRaises(ValueError):
                load_registry(path)


class Parsers(unittest.TestCase):
    def test_webster_splits_numbered_senses(self):
        raw = json.dumps({"Bank": "1. A bench. 2. A mound of earth.", "X-ray!": "skip", "ox": "A bovine."}).encode()
        rows = parse_webster_json(raw)["dictionary"]
        self.assertEqual(rows, [{"w": "bank", "defs": ["A bench.", "A mound of earth."]}, {"w": "ox", "defs": ["A bovine."]}])

    def test_wordnet_gives_definitions_synonyms_and_examples(self):
        out = parse_wn_lmf_xml_gz(gzip.compress(WN_XML))
        defs = {row["w"]: row["defs"] for row in out["dictionary"]}
        syn = {row["w"]: row["syn"] for row in out["thesaurus"]}
        self.assertEqual(defs["big"], ["above average in size", "fully developed"])
        self.assertEqual(syn["big"], ["large", "grown"])
        self.assertEqual(syn["large"], ["big"])
        self.assertEqual(out["examples"], [{"p": "a large city"}, {"p": "big boys"}])

    def test_moby_and_magpie(self):
        rows = parse_moby_txt(b"big,large,huge,big,large\nlonely\nzoo,menagerie\n")["thesaurus"]
        self.assertEqual(rows, [{"w": "big", "syn": ["large", "huge"]}, {"w": "zoo", "syn": ["menagerie"]}])
        raw = "\n".join(json.dumps(r) for r in (
            {"idiom": "bear fruit", "context": ["A secret sentence from the corpus ."]},
            {"idiom": "Bear  fruit", "context": ["Another one ."]},
            {"idiom": "at the end of the day", "context": []},
        )).encode()
        out = parse_magpie_idiom_types(raw)
        self.assertEqual(out, {"idioms": [{"p": "at the end of the day"}, {"p": "bear fruit"}]})
        self.assertNotIn("secret", json.dumps(out))

    def test_fetch_checks_sha256_and_writes_normalised_files(self):
        raw = b"big,large\nsmall,little,tiny\n"
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "t.raw"
            raw_path.write_bytes(raw)
            good = Source("t", ("thesaurus",), "ok", "https://e", hashlib.sha256(raw).hexdigest(), "moby_txt")
            self.assertEqual(fetch(good, root=Path(tmp), raw_from=raw_path), {"thesaurus": 2})
            lines = normalised_path(good, "thesaurus", Path(tmp)).read_text().splitlines()
            self.assertEqual(json.loads(lines[1]), {"syn": ["little", "tiny"], "w": "small"})
            bad = Source("t", ("thesaurus",), "ok", "https://e", "0" * 64, "moby_txt")
            with self.assertRaises(ValueError):
                fetch(bad, root=Path(tmp), raw_from=raw_path)


class Lookups(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        files = {
            "d1.jsonl": [{"w": "bank", "defs": ["a bench", "a mound"]}],
            "d2.jsonl": [{"w": "bank", "defs": ["a financial institution"]}, {"w": "ox", "defs": ["a bovine"]}],
            "t1.jsonl": [{"w": "big", "syn": ["large", "huge"]}],
            "t2.jsonl": [{"w": "big", "syn": ["large", "grown", "large"]}],
            "i1.jsonl": [{"p": "bear fruit"}],
        }
        for name, rows in files.items():
            (root / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.registry = [
            Source("d1", ("dictionary",), "ok", local="d1.jsonl"), Source("d2", ("dictionary",), "ok", local="d2.jsonl"),
            Source("t1", ("thesaurus",), "ok", local="t1.jsonl"), Source("t2", ("thesaurus",), "ok", local="t2.jsonl"),
            Source("i1", ("idioms",), "ok", local="i1.jsonl"), Source("gone", ("idioms",), "ok", local="gone.jsonl"),
        ]
        self.refs = References(root=root, registry=self.registry)

    def tearDown(self):
        self.tmp.cleanup()

    def test_definitions_keep_every_source_apart(self):
        self.assertEqual(self.refs.definitions("Bank"), {"d1": ["a bench", "a mound"], "d2": ["a financial institution"]})
        self.assertEqual(self.refs.definitions("ox"), {"d2": ["a bovine"]})
        self.assertEqual(self.refs.definitions("zzz"), {})

    def test_synonyms_count_agreeing_sources(self):
        self.assertEqual(self.refs.synonyms("big"), {"large": 2, "grown": 1, "huge": 1})
        self.assertEqual(self.refs.synonyms("big", min_sources=2), {"large": 2})
        only = References(root=Path(self.tmp.name), registry=self.registry, only=("t1",))
        self.assertEqual(only.synonyms("big"), {"large": 1, "huge": 1})

    def test_phrases_and_missing_files(self):
        self.assertEqual(self.refs.phrases("idioms"), [("i1", "bear fruit")])
        self.assertEqual(self.refs.missing, [("gone", "idioms")])
        with self.assertRaises(ValueError):
            self.refs.phrases("dictionary")
        rows = {(r["name"], r["kind"]): r["rows"] for r in self.refs.summary()}
        self.assertEqual(rows[("d2", "dictionary")], 2)
        self.assertIsNone(rows[("gone", "idioms")])

    def test_repo_local_phrasebook_is_readable(self):
        refs = References()
        phrases = [p for name, p in refs.phrases("phrasebook") if name == "repo_phrasebook"]
        self.assertEqual(len(phrases), 16)
        self.assertIn("good morning", phrases)


class LeakRule(unittest.TestCase):
    def test_clauses(self):
        self.assertEqual(clauses("To cast out; to banish. [Obs.] 2. To give up (wholly)."),
                         [["to", "cast", "out"], ["to", "banish"], ["to", "give", "up"]])
        self.assertEqual(clauses("One. Two words"), [["two", "words"]])

    def test_sub_ngrams_and_contains(self):
        inside = sub_ngrams([["a", "b", "c", "d"]], 3)
        self.assertEqual(inside, {("a", "b", "c"), ("b", "c", "d"), ("a", "b", "c", "d")})
        self.assertTrue(contains_any(["x", "a", "b", "c", "y"], {("a", "b", "c")}, range(3, 9)))
        self.assertFalse(contains_any(["a", "b", "x", "c"], {("a", "b", "c")}, range(3, 9)))

    def test_filter_drops_both_directions_and_counts(self):
        leak = LeakFilter([["to", "give", "up", "wholly"]])
        self.assertFalse(leak.ok(["to", "give", "up", "wholly"]))             # the phrase itself
        self.assertFalse(leak.ok(["he", "chose", "to", "give", "up", "wholly", "then"]))  # contains it
        self.assertFalse(leak.ok(["give", "up", "wholly"]))                    # a run inside it
        self.assertTrue(leak.ok(["to", "give", "up"]) is False)                # also a run inside it
        self.assertFalse(leak.ok(["give", "up"]))                              # two words inside it
        self.assertTrue(leak.ok(["give", "in"]))                               # unrelated two words
        self.assertTrue(leak.ok(["to", "give", "it", "up", "wholly"]))         # not contiguous
        self.assertEqual(leak.dropped, 5)

    def test_dev_split_is_stable(self):
        self.assertEqual(is_dev("a request for information"), is_dev("a request for information"))
        share = sum(is_dev(f"phrase number {i}") for i in range(2000)) / 2000
        self.assertTrue(0.09 < share < 0.16)


class Paired(unittest.TestCase):
    def test_counts_and_sign_test(self):
        from pslm.bench.order_v2 import paired

        rows = [{"phrase": "a b c"}, {"phrase": "d e f"}, {"phrase": "g h i"}, {"phrase": "j k l"}]
        right = [r["phrase"].split() for r in rows]
        wrong = [list(reversed(w)) for w in right]
        result = paired(rows, [right[0], wrong[1], wrong[2], wrong[3]], [wrong[0], right[1], right[2], right[3]])
        self.assertEqual((result["gained"], result["lost"]), (3, 1))
        self.assertAlmostEqual(result["p_value"], 0.625)
        self.assertEqual(paired(rows, right, right), {"gained": 0, "lost": 0, "p_value": 1.0})


class Thesaurus(unittest.TestCase):
    def setUp(self):
        self.base = BigramTable.from_phrases(["the large dog ran", "a large dog sat", "the big cat ran", "a huge house"])

    def test_weight_zero_is_the_plain_table(self):
        wrapped = SynonymTable.wrap(self.base, 0.0, lambda word: ["large"])
        for pair in (("the", "large"), ("big", "dog"), ("zebra", "cat"), ("<s>", "the")):
            self.assertEqual(wrapped.score(*pair), self.base.score(*pair))

    def test_synonym_evidence_lifts_an_unseen_pair(self):
        syn = {"big": ["large", "huge"], "large": ["big"]}
        wrapped = SynonymTable.wrap(self.base, 2.0, lambda word: syn.get(word, []))
        self.assertEqual(self.base.count("big", "dog"), 0)
        self.assertGreater(wrapped.score("big", "dog"), self.base.score("big", "dog"))
        # A word with no synonyms scores exactly as before.
        self.assertEqual(wrapped.score("ran", "the"), self.base.score("ran", "the"))
        # Unknown synonyms are ignored.
        other = SynonymTable.wrap(self.base, 2.0, lambda word: ["nonexistentword"])
        self.assertEqual(other.score("big", "dog"), self.base.score("big", "dog"))


class ResultLog(unittest.TestCase):
    def test_base_row_equals_order_v1(self):
        if not LOG.exists():
            self.skipTest("no order_v2 results logged yet")
        rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line]
        v1 = [json.loads(line) for line in (ROOT / "benchmarks" / "order_v1_results.jsonl").read_text().splitlines() if line]
        base = [r for r in rows if r["condition"] == "base"][-1]
        self.assertEqual(base["correct"], [r for r in v1 if r["method"] == "bigram_table"][-1]["correct"])
        self.assertEqual(base["clauses_added"], 0)
        for row in rows:
            self.assertEqual(row["n"], 1423)


if __name__ == "__main__":
    unittest.main()
