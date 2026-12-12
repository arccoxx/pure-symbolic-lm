"""The reasoning tasks and automaton steps in side/automata-language must be right, or their scores mean nothing."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automata-language"))

try:
    import numpy as np
    import torch
except ImportError:                                   # the experiments need them; the four libraries do not
    torch = None


@unittest.skipIf(torch is None, "numpy and PyTorch not installed")
class Tasks(unittest.TestCase):
    def setUp(self):
        import reasoning
        self.r = reasoning
        self.g = torch.Generator().manual_seed(0)

    def test_parity(self):
        x, y = self.r.task_parity(50, 20, self.g)
        for row, out in zip(x.tolist(), y.tolist()):
            self.assertEqual(out, [sum(row[:i + 1]) % 2 for i in range(20)])

    def test_addition_is_addition(self):
        x, y = self.r.task_addition(200, 24, self.g)
        value = lambda digits: sum(d << i for i, d in enumerate(digits))
        for row, out in zip(x.tolist(), y.tolist()):
            self.assertEqual(value([v >> 1 for v in row]) + value([v & 1 for v in row]), value(out))

    def test_brackets(self):
        x, y = self.r.task_brackets(200, 20, self.g)
        for row, out in zip(x.tolist(), y.tolist()):
            depth, broken, expected = 0, False, []
            for v in row:
                depth += 1 if v == 0 else -1
                broken = broken or depth < 0
                expected.append(int(depth == 0 and not broken))
            self.assertEqual(out, expected)
        self.assertGreater(float(y.float().mean()), 0.03)          # the "yes" answer does occur

    def test_inference_is_reachability(self):
        x, y = self.r.task_inference(200, 20, self.g)
        for row, out in zip(x.tolist(), y.tolist()):
            link, source = [v >> 1 for v in row], [v & 1 for v in row].index(1)
            reach = {source}
            i = source
            while i + 1 < 20 and link[i]:
                i += 1; reach.add(i)
            i = source
            while i - 1 >= 0 and link[i - 1]:
                i -= 1; reach.add(i)
            self.assertEqual(out, [int(k in reach) for k in range(20)])

    def test_every_model_runs_at_any_length(self):
        for name, make in self.r.MODELS.items():
            self.assertEqual(tuple(make()(torch.randint(0, 4, (3, 40))).shape), (3, 2, 40), name)


@unittest.skipIf(torch is None, "numpy and PyTorch not installed")
class Automaton(unittest.TestCase):
    def test_rule_90_draws_the_sierpinski_triangle(self):
        import ca_language
        start = np.zeros((1, 33), np.uint8); start[0, 16] = 1
        rows = ca_language.ca_features(start, 90, 4, np.arange(33)).reshape(5, 33)
        self.assertEqual(["".join(map(str, r[12:21])) for r in rows],
                         ["000010000", "000101000", "001000100", "010101010", "100000001"])

    def test_rule_110_matches_its_table(self):
        import ca_language
        for left in (0, 1):
            for centre in (0, 1):
                for right in (0, 1):
                    tape = np.array([[left, centre, right, 0, 0, 0]], np.uint8)
                    after = ca_language.ca_features(tape, 110, 1, np.arange(6))[0, 6:]
                    self.assertEqual(int(after[1]), (110 >> (left * 4 + centre * 2 + right)) & 1)

    def test_fused_model_steps_its_bits_exactly_like_the_reference(self):
        import ca_language, hybrid
        x = torch.randint(0, 28, (5, 8))
        model = hybrid.FusedCA(rule=110)
        bits = ((x[:, :, None] >> model.shifts) & 1).flatten(1)
        stepped = model.table[(torch.roll(bits, 1, 1) << 2) | (bits << 1) | torch.roll(bits, -1, 1)]
        reference = ca_language.ca_features(ca_language.to_bits(x.numpy()), 110, 1, np.arange(40))[:, 40:]
        self.assertTrue((stepped.numpy() == reference).all())


if __name__ == "__main__":
    unittest.main()
