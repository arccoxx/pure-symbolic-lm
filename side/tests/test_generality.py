"""The scorecard must read the recorded results faithfully and scale them correctly."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generality"))

import scorecard as s


class Scorecard(unittest.TestCase):
    def test_skill_scale(self):
        self.assertEqual(s.skill(None, 0.05), 0.0)            # no model is scored as guessing
        self.assertEqual(s.skill(0.05, 0.05), 0.0)
        self.assertEqual(s.skill(1.0, 0.05), 1.0)
        self.assertAlmostEqual(s.skill(0.525, 0.05), 0.5)
        self.assertEqual(s.skill(0.01, 0.05), 0.0)            # below chance does not go negative

    def test_numbers_come_from_the_logs(self):
        card = s.scorecard()
        best = card["families"]["counts, best recorded"]
        self.assertEqual(best["raw"]["sound"], s.pick(s.rows("g2p_v3_results.jsonl"), mode="joint_transducer")["exact"])
        self.assertEqual(best["raw"]["meaning"], s.pick(s.rows("define_v1_results.jsonl"), chosen_on_dev=True)["top1"])
        self.assertEqual(best["raw"]["order"], s.rows("order_v6_results.jsonl")[-1]["exact"])

    def test_tuned_runs_use_the_dev_choice_not_the_best_test_number(self):
        define = s.rows("define_v1_results.jsonl")
        chosen = s.pick(define, chosen_on_dev=True)["top1"]
        self.assertLess(chosen, max(r["top1"] for r in define))
        self.assertEqual(s.scorecard()["families"]["counts, best recorded"]["raw"]["meaning"], chosen)

    def test_summaries(self):
        for family in s.scorecard()["families"].values():
            skills = family["skill"]
            self.assertAlmostEqual(family["mean_skill"], sum(skills.values()) / 3)
            self.assertEqual(family["weakest_skill"], min(skills.values()))
            self.assertLessEqual(family["weakest_skill"], family["mean_skill"])

    def test_missing_run_is_an_error_not_a_silent_zero(self):
        with self.assertRaises(LookupError):
            s.pick(s.rows("g2p_v3_results.jsonl"), mode="no such mode")


if __name__ == "__main__":
    unittest.main()
