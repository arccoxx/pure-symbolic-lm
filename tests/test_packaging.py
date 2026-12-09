"""The explicit package list in pyproject.toml must match the directories on disk."""

import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Packaging(unittest.TestCase):
    def setUp(self):
        self.config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]

    def test_every_source_package_is_listed(self):
        found = set()
        for top in ("pslm", "vendor"):
            for path in (ROOT / top).rglob("*.py"):
                if "__pycache__" in path.parts:
                    continue
                found.add(".".join(path.parent.relative_to(ROOT).parts))
        listed = set(self.config["packages"]) - {"pslm._stack"}
        self.assertEqual(found - listed, set(), "package directories missing from pyproject.toml")
        self.assertEqual(listed - found, set(), "pyproject.toml lists packages that do not exist")

    def test_the_stack_ships_as_pslm_stack(self):
        self.assertIn("pslm._stack", self.config["packages"])
        self.assertEqual(self.config["package-dir"]["pslm._stack"], "data/stack")
        self.assertEqual(self.config["package-data"]["pslm._stack"], ["*"])
        self.assertTrue((ROOT / "data" / "stack" / "nrl_rules.json").is_file())
        self.assertFalse((ROOT / "pslm" / "_stack").exists(), "the stack must not be copied into the source tree")

    def test_scripts_point_at_real_functions(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        from pslm import say
        from pslm.bench import run

        self.assertEqual(project["scripts"]["pslm-say"], "pslm.say:main")
        self.assertTrue(callable(say.main) and callable(run.main))


if __name__ == "__main__":
    unittest.main()
