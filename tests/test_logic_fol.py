"""forall and exists as folds over a finite domain."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.core.logic.bits import InternTable, Model  # noqa: E402
from pslm.core.logic.fol import exists, forall  # noqa: E402


class FirstOrderTests(unittest.TestCase):
    def test_folds_and_empty_domain(self):
        table = InternTable()
        atoms = {table.pack("IsA", "dog", "animal"), table.pack("IsA", "cat", "animal")}
        model = Model(table, atoms)
        self.assertEqual(forall(model, "IsA", "animal", ["dog", "cat"])["output"], "true")
        self.assertEqual(forall(model, "IsA", "animal", ["dog", "rock"])["output"], "false")
        self.assertEqual(exists(model, "IsA", "animal", ["rock", "dog"])["output"], "true")
        self.assertEqual(exists(model, "IsA", "animal", ["rock"])["output"], "false")
        self.assertEqual(forall(model, "IsA", "animal", [])["output"], "true")
        self.assertEqual(exists(model, "IsA", "animal", [])["output"], "false")
        self.assertTrue(any(step["id"] == "logic:forall" for step in forall(model, "IsA", "animal", ["dog"])["trace"]))

    def test_contradictory_model_blocks_the_fold(self):
        table = InternTable()
        left = table.pack("IsA", "a", "b")
        right = table.pack("IsA", "b", "a")
        model = Model(table, {left, right}, [(left, right)])
        result = exists(model, "IsA", "b", ["a"])
        self.assertEqual(result["output"], "unknown")
        self.assertEqual(result["status"], "contradiction")
