import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ai_origins as ao


class Umbrella(unittest.TestCase):
    def test_every_catalogue_entry_is_a_real_object(self):
        rows = ao.catalogue()
        self.assertGreater(len(rows), 45)
        self.assertEqual(len({r["name"] for r in rows}), len(rows))
        for row in rows:
            self.assertTrue(callable(ao.get(row["name"])), row["name"])
            self.assertIs(ao.get(row["name"]), getattr(getattr(ao, row["library"]), row["name"]))

    def test_all_four_libraries_work_through_one_import(self):
        self.assertEqual(ao.solomonoff.ContextTreeWeighting(6).fit("011" * 20).predict(), 0)
        self.assertAlmostEqual(ao.shannon.entropy("aabc"), 1.5)
        import random
        rng = random.Random(0)
        noise = bytes(rng.randrange(256) for _ in range(3000))
        other = bytes(rng.randrange(256) for _ in range(3000))
        self.assertLess(ao.kolmogorov.ncd(noise, noise), 0.2)
        self.assertGreater(ao.kolmogorov.ncd(noise, other), 0.9)
        self.assertTrue(ao.dartmouth.prove("p | ~p").proved)

    def test_search(self):
        self.assertIn("entropy", [r["name"] for r in ao.find("entropy")])
        self.assertTrue(all("Shannon" in r["person"] for r in ao.by_person("shannon")))
        self.assertGreaterEqual(len(ao.by_person("Solomonoff")), 5)
        self.assertEqual(ao.find("no such thing anywhere"), [])
        with self.assertRaises(KeyError):
            ao.get("NoSuchModel")

    def test_table_and_command_line(self):
        self.assertEqual(ao.table().count("\n"), len(ao.catalogue()) + 1)
        from ai_origins.__main__ import main
        self.assertEqual(main(["Kolmogorov"]), 0)


if __name__ == "__main__":
    unittest.main()
