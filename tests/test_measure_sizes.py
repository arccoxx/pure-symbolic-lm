"""Unit tests for the size-measurement helpers. No network, no corpora."""

import json
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import measure_sizes as ms  # noqa: E402


def _have_codecs() -> bool:
    return shutil.which("zstd") is not None and shutil.which("xz") is not None


class MeasureSizeTests(unittest.TestCase):
    def test_headword_normalizer_is_single_token(self):
        self.assertEqual(ms.norm_head("Abandon"), "abandon")
        self.assertEqual(ms.norm_head("DON'T"), "don't")
        self.assertIsNone(ms.norm_head("New York"))
        self.assertIsNone(ms.norm_head("well-known"))
        self.assertIsNone(ms.norm_head("A 1"))

    def test_frequency_filter_keeps_ranked_wordforms(self):
        text = "you 10\n123 9\n's 8\ndon't 7\nwell-known 6\nTHE 5\n"
        path = Path(self.id().replace(".", "_") + ".freq")
        # unique file in tmp via NamedTemporary... use the test's tmp if present
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            freq = Path(tmp) / "freq.txt"
            freq.write_text(text, encoding="utf-8")
            words, sets, cutoffs = ms.load_freq(freq, limit=100)
        self.assertEqual([w for w, _ in words], ["you", "don't", "the"])
        self.assertEqual(sets[5000], {"you", "don't", "the"})
        self.assertEqual(cutoffs[5000]["word"], "the")

    def test_jsonl_accumulator_byte_count(self):
        self.assertTrue(
            _have_codecs(),
            "zstd and xz are required. Install zstd and xz-utils. A missing codec is a failed check, not a skip.",
        )
        acc = ms.Acc()
        acc.add_obj({"b": 1, "a": "x"})
        stats = acc.finish()
        line = ms.dumps_line({"b": 1, "a": "x"})
        self.assertEqual(stats["records"], 1)
        self.assertEqual(stats["jsonl_bytes"], len(line))
        self.assertEqual(line, b'{"a":"x","b":1}\n')
        self.assertGreater(stats["gzip6"], 0)
        self.assertGreater(stats["zstd3"], 0)
        self.assertGreater(stats["xz1"], 0)
        self.assertFalse(stats["estimated"])

    def test_append_jsonl_preserves_existing_prefix(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.jsonl"
            ms.append_jsonl(path, {"a": 1})
            first = path.read_bytes()
            ms.append_jsonl(path, {"b": 2})
            data = path.read_bytes()
            self.assertTrue(data.startswith(first))
            lines = data.decode().splitlines()
            self.assertEqual(json.loads(lines[0]), {"a": 1})
            self.assertEqual(json.loads(lines[1]), {"b": 2})
            self.assertEqual(len(lines), 2)

    def test_concept_split(self):
        self.assertEqual(ms.split_concept("/c/en/black_cat/n"), ("en", "black cat"))
        self.assertEqual(ms.split_concept("/c/en/cat"), ("en", "cat"))
        self.assertEqual(ms.split_concept("/r/IsA"), (None, None))

    def test_stack_sum_does_not_invent_missing_parts(self):
        stacks = ms.build_stacks({})
        self.assertIsNone(stacks["rules_only"]["bytes"])
        self.assertTrue(stacks["rules_only"]["missing"])

    def test_committed_measurement_log_is_intact(self):
        log = ROOT / "benchmarks" / "size_measurements.jsonl"
        lines = log.read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(lines), 1)
        first = json.loads(lines[0])
        self.assertEqual(first["kind"], "size-measurement")
        self.assertEqual(first["meta"]["measured_at_utc"], "2026-12-08T18:50:00Z")
        self.assertEqual(first["meta"]["git_head"], "fab0218bbe61766559e24d50ee3f78658de66b65")
        self.assertFalse(first["meta"]["git_dirty"])
        stacks = first["stacks"]
        self.assertEqual(stacks["full_lossless_distributed_compressed"]["bytes"], 1426025191)
        self.assertEqual(stacks["full_projected_one_source_each_uncompressed"]["bytes"], 585077947)
        self.assertEqual(stacks["pruned_top5k_uncompressed_jsonl"]["bytes"], 13992799)
        wikidata = first["sources"]["wikidata_head"]
        self.assertEqual(wikidata["content_length"], 104284183510)
        self.assertNotIn("uncompressed_bytes", wikidata)
        nrl = first["sources"]["nrl_eng_to_ipa"]
        self.assertEqual(nrl["rules"], 329)
        self.assertEqual(nrl["pin"]["bytes"], 8453)


if __name__ == "__main__":
    unittest.main()
