"""Propositional AND, OR, NOT, overflow, and contradiction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.core.logic.bits import ENTITY_LIMIT, PREDICATE_BITS, SUBJECT_BITS, InternTable, Model, bitstring  # noqa: E402
from pslm.core.logic.propositional import atom_holds, conj, disj, neg  # noqa: E402
from pslm.core.ontology import Ontology  # noqa: E402
from pslm.core.logic.ontology_bridge import model_from_ontology  # noqa: E402


class PropositionalTests(unittest.TestCase):
    def test_widths_and_bit_layout(self):
        self.assertEqual(PREDICATE_BITS, 8)
        self.assertEqual(SUBJECT_BITS, 12)
        table = InternTable()
        packed = table.pack("IsA", "dog", "animal")
        self.assertIsNotNone(packed)
        self.assertEqual(len(bitstring(packed)), 32)
        self.assertEqual(table.unpack(packed), ("IsA", "dog", "animal"))

    def test_and_or_not_use_a_finite_domain(self):
        table = InternTable()
        dog = table.pack("IsA", "dog", "animal")
        cat = table.pack("IsA", "cat", "animal")
        model = Model(table, {dog})
        domain = {dog, cat}
        both = conj(atom_holds(model, dog), atom_holds(model, cat))
        either = disj(atom_holds(model, dog), atom_holds(model, cat))
        flipped = neg(atom_holds(model, cat), domain, cat)
        self.assertEqual(both["output"], "false")
        self.assertEqual(either["output"], "true")
        self.assertEqual(flipped["output"], "true")
        missing = neg(atom_holds(model, cat), None, cat)
        self.assertEqual(missing["output"], "unknown")
        self.assertTrue(any(step["id"] == "logic:negation-needs-domain" for step in missing["trace"]))

    def test_entity_overflow_does_not_wrap(self):
        table = InternTable()
        for index in range(ENTITY_LIMIT - 1):
            self.assertIsNotNone(table.entity(f"e{index}"))
        self.assertIsNone(table.entity("overflow"))
        self.assertIsNone(table.pack("IsA", "overflow", "animal"))

    def test_contradictory_isa_pair_is_unknown(self):
        strings = ["pslfixa", "pslfixb", "IsA"]
        edges = [(0, 2, 1), (1, 2, 0)]
        model, traces = model_from_ontology(Ontology(strings, edges))
        guarded = atom_holds(model, next(iter(model.atoms)))
        self.assertEqual(guarded["output"], "unknown")
        self.assertEqual(guarded["status"], "contradiction")
        self.assertGreaterEqual(len([step for step in traces if step["id"] == "logic:contradict"]), 2)
