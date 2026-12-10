"""Induced brackets and the treebank reader used to grade them."""

import tempfile
import unittest
from pathlib import Path

from pslm.grammar import bracket, gold_spans, left_branching, read_conllu, right_branching, spans_of

CONLLU = """# text = The big dog sat on the mat.
1\tThe\tthe\tDET\tDT\t_\t3\tdet\t_\t_
2\tbig\tbig\tADJ\tJJ\t_\t3\tamod\t_\t_
3\tdog\tdog\tNOUN\tNN\t_\t4\tnsubj\t_\t_
4\tsat\tsit\tVERB\tVBD\t_\t0\troot\t_\t_
5\ton\ton\tADP\tIN\t_\t7\tcase\t_\t_
6\tthe\tthe\tDET\tDT\t_\t7\tdet\t_\t_
7\tmat\tmat\tNOUN\tNN\t_\t4\tobl\t_\t_
8\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_

# text = Don't go, now!
1-2\tDon't\t_\t_\t_\t_\t_\t_\t_\t_
1\tDo\tdo\tAUX\tVBP\t_\t3\taux\t_\t_
2\tn't\tnot\tPART\tRB\t_\t3\tadvmod\t_\t_
3\tgo\tgo\tVERB\tVB\t_\t0\troot\t_\t_
4\t,\t,\tPUNCT\t,\t_\t5\tpunct\t_\t_
5\tnow\tnow\tADV\tRB\t_\t3\tadvmod\t_\t_
5.1\tghost\tghost\tX\tX\t_\t_\t_\t_\t_
6\t!\t!\tPUNCT\t.\t_\t3\tpunct\t_\t_
"""


class Treebank(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "t.conllu"
        path.write_text(CONLLU, encoding="utf-8")
        self.sentences = read_conllu(path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_punctuation_ranges_and_empty_nodes_are_dropped_and_heads_renumbered(self):
        first, second = self.sentences
        self.assertEqual([w for w, _p, _h in first], ["the", "big", "dog", "sat", "on", "the", "mat"])
        self.assertEqual([h for _w, _p, h in first], [3, 3, 4, 0, 7, 7, 4])
        self.assertEqual([(w, p, h) for w, p, h in second], [("do", "AUX", 3), ("n't", "PART", 3), ("go", "VERB", 0), ("now", "ADV", 3)])

    def test_gold_spans_are_dependent_spans(self):
        self.assertEqual(gold_spans(self.sentences[0]), {(0, 3), (4, 7)})    # "the big dog", "on the mat"
        self.assertEqual(gold_spans(self.sentences[1]), set())               # only the whole sentence, which is excluded

    def test_a_gap_makes_no_span(self):
        # word 1 depends on word 3, word 2 on the root: the span of word 3 would skip word 2
        sentence = [("a", "X", 3), ("b", "X", 4), ("c", "X", 4), ("d", "X", 0)]
        self.assertEqual(gold_spans(sentence), set())


class Trees(unittest.TestCase):
    def test_weakest_join_is_cut_first(self):
        # the big dog | sat | on the mat : weak joins at 2 and 3
        strength = [5.0, 6.0, 1.0, 0.5, 4.0, 7.0]
        tree = bracket(7, lambda i: strength[i])
        self.assertEqual(spans_of(tree), {(0, 4), (0, 3), (1, 3), (4, 7), (5, 7)})
        self.assertIn((0, 3), spans_of(tree))
        self.assertIn((4, 7), spans_of(tree))

    def test_ties_cut_left_and_small_inputs(self):
        self.assertEqual(bracket(3, lambda i: 1.0), [0, [1, 2]])
        self.assertEqual(bracket(1, lambda i: 0.0), 0)
        self.assertEqual(bracket(0, lambda i: 0.0), [])
        self.assertEqual(spans_of(bracket(2, lambda i: 0.0)), set())

    def test_branching_baselines(self):
        self.assertEqual(right_branching(4), [0, [1, [2, 3]]])
        self.assertEqual(left_branching(4), [[[0, 1], 2], 3])
        self.assertEqual(spans_of(right_branching(4)), {(1, 4), (2, 4)})
        self.assertEqual(spans_of(left_branching(4)), {(0, 2), (0, 3)})
        self.assertEqual(spans_of(right_branching(1)), set())

    def test_every_binary_tree_has_n_minus_two_inner_spans(self):
        for n in range(2, 9):
            for tree in (right_branching(n), left_branching(n), bracket(n, lambda i: (i * 7) % 5)):
                self.assertEqual(len(spans_of(tree)), n - 2)


if __name__ == "__main__":
    unittest.main()


class GrammarLog(unittest.TestCase):
    def test_logged_run_is_consistent(self):
        import json

        log = Path(__file__).resolve().parents[1] / "benchmarks" / "grammar_v1_results.jsonl"
        if not log.exists():
            self.skipTest("no grammar_v1 results logged yet")
        report = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        tags = {row["method"]: row for row in report["tags"]}
        brackets = {row["method"]: row for row in report["brackets"]}
        chosen_tags = [row for row in report["tags"] if row.get("chosen_on_dev")]
        chosen_tree = [row for row in report["brackets"] if row.get("chosen_on_dev")]
        self.assertEqual((len(chosen_tags), len(chosen_tree)), (1, 1))
        self.assertTrue(chosen_tags[0]["method"].startswith("induced"))
        self.assertTrue(chosen_tree[0]["induced"])
        deal = tags[chosen_tags[0]["method"].replace("induced", "same sizes, words dealt at random")]
        self.assertGreater(chosen_tags[0]["accuracy"], deal["accuracy"])
        for row in report["brackets"]:
            if "matched" in row:
                self.assertAlmostEqual(row["precision"], row["matched"] / row["predicted_spans"])
                self.assertAlmostEqual(row["recall"], row["matched"] / row["gold_spans"])
        self.assertGreater(chosen_tree[0]["f1"], brackets["random trees (mean of 5)"]["f1"])
