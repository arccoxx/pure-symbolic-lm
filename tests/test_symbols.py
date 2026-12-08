"""Every symbol round-trips Unicode, ASCII fallback, LaTeX, and id."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.symbols import load_symbols, round_trip  # noqa: E402


class SymbolTests(unittest.TestCase):
    def test_round_trip_and_finite_base_layer(self):
        loaded = load_symbols()
        rows = loaded["rows"]
        self.assertEqual([row["id"] for row in rows[:128]], list(range(128)))
        self.assertEqual(rows[0x2200 and 0]["layer"], "ascii")
        logic = [row for row in rows if row["layer"] == "logic"]
        names = {row["name"] for row in logic}
        self.assertIn("FOR ALL", names)
        self.assertIn("THERE EXISTS", names)
        self.assertIn("LOGICAL AND", names)
        self.assertIn("NOT SIGN", names)
        self.assertIn("RIGHTWARDS ARROW", names)
        self.assertIn("WHITE SQUARE", names)
        self.assertIn("WHITE DIAMOND", names)
        for row in rows:
            self.assertEqual(round_trip(loaded["by"], row), row["id"])

    def test_compositions_are_not_table_entries(self):
        loaded = load_symbols()
        spellings = {row["ascii"] for row in loaded["rows"]}
        self.assertNotIn("forall x. P(x)", spellings)
        self.assertIn("forall", spellings)
        self.assertIn("and", spellings)
