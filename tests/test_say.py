"""The pronounce-a-word command."""

import contextlib
import io
import json
import unittest

from pslm.core.engine import Engine
from pslm.say import explain, main, render


class Say(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_every_sound_is_tied_to_letters_and_a_rule(self):
        info = explain(self.engine, "cat")
        self.assertEqual(info["output"], "K AE T")
        self.assertEqual([step["letters"] for step in info["steps"]], ["c", "a", "t"])
        self.assertEqual([step["sounds"] for step in info["steps"]], ["K", "AE", "T"])
        self.assertTrue(all(step["rule"].startswith("nrl:") for step in info["steps"]))

    def test_steps_rebuild_the_word_and_the_output(self):
        for word in ("cat", "make", "phone", "through", "ship", "happiness", "quick", "school"):
            info = explain(self.engine, word)
            self.assertEqual("".join(step["letters"] for step in info["steps"]), word, word)
            self.assertEqual(" ".join(step["sounds"] for step in info["steps"] if step["sounds"]), info["output"], word)

    def test_context_rules_and_silent_letters_are_parsed(self):
        info = explain(self.engine, "make")
        self.assertEqual([step["letters"] for step in info["steps"]], ["m", "a", "k", "e"])
        self.assertEqual(info["steps"][-1]["sounds"], "")
        self.assertIn("(silent)", render(info))
        self.assertNotIn("?", [step["letters"] for step in info["steps"]])

    def test_homograph_is_reported_with_both_readings(self):
        info = explain(self.engine, "read")
        self.assertEqual(info["output"], "unknown")
        self.assertEqual(info["listed_readings"], ["R EH D", "R IY D"])
        self.assertEqual(info["steps"], [])
        text = render(info)
        self.assertIn("more than one listed pronunciation", text)
        self.assertIn("R IY D", text)

    def test_command_line_text_and_json(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["cat", "through"]), 0)
        text = out.getvalue()
        self.assertIn("cat  ->  K AE T", text)
        self.assertIn("through  ->  TH R UW", text)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["--json", "cat", "dog"]), 0)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([row["word"] for row in rows], ["cat", "dog"])
        self.assertEqual(rows[0]["output"], self.engine.answer("spelling-to-sound", "cat")["output"])


if __name__ == "__main__":
    unittest.main()
