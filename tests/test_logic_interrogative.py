"""Question patterns return bindings or unknown."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.core.logic.bits import InternTable, Model  # noqa: E402
from pslm.core.logic.questions import ask  # noqa: E402
from pslm.core.ontology import Ontology  # noqa: E402
from pslm.core.logic.ontology_bridge import model_from_ontology  # noqa: E402


class InterrogativeTests(unittest.TestCase):
    def test_variable_object_returns_bindings(self):
        table = InternTable()
        atoms = {table.pack("IsA", "dog", "animal"), table.pack("IsA", "dog", "pet")}
        model = Model(table, atoms)
        found = ask(model, "IsA", "dog", None)
        self.assertEqual(found["status"], "ok")
        self.assertEqual(found["output"], "animal|pet")
        self.assertEqual(len(found["bindings"]), 2)
        missing = ask(model, "IsA", "rock", None)
        self.assertEqual(missing["output"], "unknown")
        self.assertEqual(missing["status"], "unknown")

    def test_ontology_edge_round_trips_and_a_cycle_blocks_the_question(self):
        strings = ["dog", "animal", "IsA"]
        model, _traces = model_from_ontology(Ontology(strings, [(0, 2, 1)]))
        found = ask(model, "IsA", "dog", None)
        self.assertEqual(found["output"], "animal")
        cycle_strings = ["pslfixa", "pslfixb", "IsA"]
        cycle, _traces = model_from_ontology(Ontology(cycle_strings, [(0, 2, 1), (1, 2, 0)]))
        blocked = ask(cycle, "IsA", "pslfixa", None)
        self.assertEqual(blocked["output"], "unknown")
        self.assertEqual(blocked["status"], "contradiction")
        blob = " ".join(step["detail"] for step in blocked["trace"])
        self.assertIn("0", blob)
        self.assertEqual(len(blocked["trace"]), 2)
