"""Held-out v2 uses CMUdict. v1 and the old benchmark rows stay put."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.bench.cmu_map import map_pronunciation, map_token  # noqa: E402
from pslm.bench.scoring import similarity  # noqa: E402
from pslm.core.engine import Engine  # noqa: E402
from pslm.neural.rank import Ranker  # noqa: E402


V1_SHA = "7c5e5ceabe2aa215d84f094bddf65134a9c81a9452cfa444561f5e9d857843d2"


class MappingTests(unittest.TestCase):
    def test_documented_cmu_to_nrl_rules(self):
        self.assertEqual(map_token("AE1"), "AE")
        self.assertEqual(map_token("AH0"), "AX")
        self.assertEqual(map_token("AH1"), "AH")
        self.assertEqual(map_token("NG"), "NX")
        self.assertEqual(map_pronunciation("F OW1 N"), "F OW N")

    def test_partial_credit_is_between_exact_and_mismatch(self):
        self.assertEqual(similarity("K AE T", "K AE T"), 1.0)
        self.assertEqual(similarity("unknown", "K AE T"), 0.0)
        self.assertGreater(similarity("K AE D", "K AE T"), 0.0)
        self.assertLess(similarity("K AE D", "K AE T"), 1.0)


class HeldoutV2Tests(unittest.TestCase):
    def test_v1_file_is_unchanged(self):
        path = ROOT / "data" / "heldout" / "heldout.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(digest, V1_SHA)
        self.assertEqual(digest, (ROOT / "data" / "heldout" / "heldout.sha256").read_text().strip())

    def test_v2_gold_is_not_the_nrl_output(self):
        path = ROOT / "data" / "heldout" / "heldout_v2.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        recorded = (ROOT / "data" / "heldout" / "heldout_v2.sha256").read_text().split()[0]
        self.assertEqual(digest, "1d4003fe0ce6a1308bb52237ed39daae7d049fd8637958d85cfb14d1aeceb275")
        self.assertEqual(digest, recorded)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        phone = next(row for row in rows if row["input"] == "phone" and row["task"] == "spelling-to-sound")
        engine = Engine(ROOT / "data" / "stack")
        nrl, _status, _trace = engine.rules.translate("phone")
        self.assertNotEqual(phone["gold"], nrl)
        self.assertEqual(phone["gold"], "F OW N")
        train = {
            (row["task"], row["input"])
            for row in (ROOT / "data" / "train" / "train_v2.jsonl").read_text().splitlines()
            if row
            for row in [json.loads(row)]
        }
        held = {(row["task"], row["input"]) for row in rows}
        self.assertTrue(held.isdisjoint(train))

    def test_first_result_line_is_still_the_original_run(self):
        first = json.loads((ROOT / "benchmarks" / "results.jsonl").read_text().splitlines()[0])
        self.assertEqual(first["utc"], "2026-12-08T19:09:27Z")
        self.assertEqual(first["accuracy"], 0.875)


class FairnessTests(unittest.TestCase):
    def test_ranker_can_prefer_the_second_candidate(self):
        from pslm.neural.rank import candidate_features

        ranker = Ranker()
        primary = candidate_features("K AE T")
        other = candidate_features("F OW N")
        ranker.fit([(primary, 0.0), (other, 1.0)])
        self.assertEqual(ranker.choose(["K AE T", "F OW N"]), "F OW N")

    def test_retrieval_uses_the_phrasebook(self):
        from pslm.baselines.retrieval import RetrievalBaseline

        engine = Engine(ROOT / "data" / "stack")
        baseline = RetrievalBaseline(engine, preference="numpy")
        baseline.fit([])
        self.assertIn("gratitude", baseline.predict("phrasebook", "thank you"))

    def test_mlp_emits_phoneme_tokens_not_a_closed_sentence_label(self):
        from pslm.baselines.mlp import MLPBaseline

        model = MLPBaseline("numpy")
        model.fit(
            [
                {"gold": "K AE T", "input": "cat", "task": "spelling-to-sound"},
                {"gold": "D AO G", "input": "dog", "task": "spelling-to-sound"},
                {"gold": "F IH SH", "input": "fish", "task": "spelling-to-sound"},
            ]
        )
        output = model.predict("spelling-to-sound", "cap")
        self.assertNotIn("+", output)
        for token in output.split():
            self.assertNotIn(" ", token)
            self.assertTrue(token.isupper() or token == "unknown")


class StressFixtureTests(unittest.TestCase):
    def test_corrections_do_not_touch_the_real_stack(self):
        real = ROOT / "data" / "stack" / "corrections.jsonl"
        before = real.read_bytes()
        from pslm.stress.eval import fixture_engine

        engine, _root = fixture_engine(ROOT / "data" / "stack")
        cycle = engine.answer("ontology", "pslfixa IsA")
        conflict = engine.answer("ontology", "pslfixp PartOf")
        added = engine.answer("ontology", "pslfixok IsA")
        self.assertEqual(cycle["output"], "unknown")
        self.assertEqual(cycle["status"], "contradiction")
        self.assertTrue(any(step["id"] == "onto:cycle" for step in cycle["trace"]))
        self.assertEqual(conflict["output"], "unknown")
        self.assertEqual(conflict["status"], "contradiction")
        self.assertEqual(added["output"], "pslfixkind")
        self.assertEqual(real.read_bytes(), before)
        self.assertEqual(before, b"")
        stress = ROOT / "data" / "stress" / "stress.jsonl"
        digest = hashlib.sha256(stress.read_bytes()).hexdigest()
        self.assertEqual(digest, "f6d9e2edffb29d955fd4db116b9c851649df38fcdfad6ead23d946545374b26c")
        self.assertEqual(digest, (ROOT / "data" / "stress" / "stress.sha256").read_text().split()[0])
