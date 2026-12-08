"""always, eventually, until, and next on a finite trace."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pslm.core.logic.bits import InternTable  # noqa: E402
from pslm.core.logic.temporal import always, eventually, next_holds, until  # noqa: E402


class TemporalTests(unittest.TestCase):
    def setUp(self):
        table = InternTable()
        self.pending = table.pack("Holds", "door", "shut")
        self.goal = table.pack("Holds", "door", "open")
        self.states = [
            {self.pending},
            {self.pending},
            {self.goal},
        ]

    def test_operators_follow_the_trace(self):
        self.assertEqual(always(self.states, self.pending)["output"], "false")
        self.assertEqual(always(self.states[:2], self.pending)["output"], "true")
        self.assertEqual(eventually(self.states, self.goal)["output"], "true")
        self.assertEqual(eventually([], self.goal)["output"], "false")
        self.assertEqual(always([], self.pending)["output"], "true")
        self.assertEqual(until(self.states, self.pending, self.goal)["output"], "true")
        self.assertEqual(next_holds(self.states, self.pending, 0)["output"], "true")
        self.assertEqual(next_holds(self.states, self.goal, 2)["output"], "unknown")
        self.assertTrue(any(step["id"] == "logic:next-missing" for step in next_holds(self.states, self.goal, 2)["trace"]))

    def test_conflicting_state_is_unknown(self):
        states = [{self.pending, self.goal}]
        result = always(states, self.pending, [(self.pending, self.goal)])
        self.assertEqual(result["output"], "unknown")
        self.assertEqual(result["status"], "contradiction")
        self.assertEqual(len([step for step in result["trace"] if step["id"] == "logic:contradict"]), 2)
