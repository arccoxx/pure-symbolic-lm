"""Definitional filter and the top-5k projection. No network."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.sources.copula import definitional_triples, project_top5k  # noqa: E402


class SourceYieldTests(unittest.TestCase):
    def test_filter_keeps_in_vocabulary_copulas_with_offsets(self):
        text = "A dog is a mammal. The rock is an mineral. Paris is a city."
        rows = definitional_triples(text, {"dog", "paris"})
        self.assertEqual([(row["subject"], row["object"]) for row in rows], [("dog", "mammal"), ("paris", "city")])
        self.assertTrue(all(":" in row["provenance"] for row in rows))
        self.assertEqual(definitional_triples("nothing here", {"dog"}), [])

    def test_projection_scales_the_sample(self):
        projected = project_top5k(10, 4, population=5000)
        self.assertEqual(projected["projected_edges"], 2000)
        self.assertEqual(projected["edges_per_article"], 0.4)
        self.assertEqual(project_top5k(0, 3)["projected_edges"], 0)
