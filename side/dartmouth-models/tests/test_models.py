import random
import unittest

from dartmouth_models import (GPS, HebbianMemory, Homeostat, MazeReinforcer, Operator, Pandemonium, Perceptron,
                              SelfPlayLearner, TicTacToe, genetic_search, grid_features, lisp, threshold_unit)


class McCarthy(unittest.TestCase):
    def test_primitives(self):
        self.assertEqual(lisp("(car '(a b c))"), "a")
        self.assertEqual(lisp("(cdr '(a b c))"), ["b", "c"])
        self.assertEqual(lisp("(cons 'a '(b c))"), ["a", "b", "c"])
        self.assertEqual(lisp("(atom 'a)"), "t")
        self.assertEqual(lisp("(atom '(a))"), [])
        self.assertEqual(lisp("(eq 'a 'a)"), "t")
        self.assertEqual(lisp("(cond ((eq 'a 'b) 'first) (t 'second))"), "second")

    def test_recursion_with_label(self):
        self.assertEqual(lisp("((label fact (lambda (n) (cond ((eq n 0) 1) (t (* n (fact (- n 1))))))) 10)"), 3628800)

    def test_define_and_list_functions(self):
        program = """
        (define append (lambda (a b) (cond ((eq a '()) b) (t (cons (car a) (append (cdr a) b))))))
        (define reverse (lambda (x) (cond ((eq x '()) '()) (t (append (reverse (cdr x)) (cons (car x) '()))))))
        (reverse '(1 2 3 4))
        """
        self.assertEqual(lisp(program), [4, 3, 2, 1])

    def test_closures_keep_their_environment(self):
        self.assertEqual(lisp("(define adder (lambda (n) (lambda (x) (+ x n)))) ((adder 3) 4)"), 7)

    def test_deep_tail_recursion_does_not_overflow(self):
        self.assertEqual(lisp("(define count (lambda (n acc) (cond ((eq n 0) acc) (t (count (- n 1) (+ acc 1)))))) (count 50000 0)"), 50000)

    def test_errors_are_reported(self):
        with self.assertRaises(NameError):
            lisp("(nosuch 1)")
        with self.assertRaises(SyntaxError):
            lisp("(car '(a b)")


class NewellSimon(unittest.TestCase):
    def test_monkey_and_bananas(self):
        operators = [
            Operator("walk to box", needs={"at door"}, adds={"at box"}, removes={"at door"}),
            Operator("push box under bananas", needs={"at box"}, adds={"box under bananas", "at bananas"}, removes={"at box"}),
            Operator("climb box", needs={"box under bananas", "at bananas"}, adds={"on box"}, removes=set()),
            Operator("grab bananas", needs={"on box"}, adds={"has bananas"}, removes=set()),
        ]
        plan = GPS(operators).solve(start={"at door"}, goals={"has bananas"})
        self.assertEqual(plan, ["walk to box", "push box under bananas", "climb box", "grab bananas"])

    def test_plan_really_reaches_the_goal(self):
        operators = [Operator("a", needs=set(), adds={"p"}), Operator("b", needs={"p"}, adds={"q"}),
                     Operator("c", needs={"p", "q"}, adds={"r"})]
        plan = GPS(operators).solve(set(), {"r"})
        state = set()
        for name in plan:
            op = next(o for o in operators if o.name == name)
            self.assertTrue(op.needs <= state)
            state = (state - op.removes) | op.adds
        self.assertIn("r", state)

    def test_impossible_goal_returns_none(self):
        self.assertIsNone(GPS([Operator("a", needs={"x"}, adds={"y"})]).solve(set(), {"y"}))
        self.assertIsNone(GPS([Operator("a", needs={"y"}, adds={"x"}), Operator("b", needs={"x"}, adds={"y"})]).solve(set(), {"y"}))


class Samuel(unittest.TestCase):
    def test_self_play_learns_not_to_lose(self):
        learner = SelfPlayLearner(seed=0).train(30000)
        first = learner.play_against_random(1000, "X")
        second = learner.play_against_random(1000, "O")
        self.assertLessEqual(first["loss"], 5)
        self.assertGreater(first["win"], 900)
        self.assertLessEqual(second["loss"], 30)
        untrained = SelfPlayLearner(seed=0).play_against_random(1000, "X")
        self.assertGreater(untrained["loss"], first["loss"] + 50)


LETTERS = {
    "T": "11111" "00100" "00100" "00100" "00100",
    "L": "10000" "10000" "10000" "10000" "11111",
    "X": "10001" "01010" "00100" "01010" "10001",
    "O": "01110" "10001" "10001" "10001" "01110",
    "H": "10001" "10001" "11111" "10001" "10001",
}


def noisy(letter, flips, rng):
    grid = [int(c) for c in LETTERS[letter]]
    for i in rng.sample(range(25), flips):
        grid[i] ^= 1
    return grid


class Selfridge(unittest.TestCase):
    def test_recognises_noisy_letters(self):
        rng = random.Random(0)
        train = [(noisy(l, 2, rng), l) for l in LETTERS for _ in range(40)]
        test = [(noisy(l, 2, rng), l) for l in LETTERS for _ in range(40)]
        model = Pandemonium(grid_features(5, 5)).fit([g for g, _ in train], [l for _, l in train])
        self.assertGreater(model.score([g for g, _ in test], [l for _, l in test]), 0.9)
        self.assertEqual(len(model.worth()), len(model.features))


class Neurons(unittest.TestCase):
    def test_threshold_units_build_xor(self):
        either, both = threshold_unit([1, 1], 1), threshold_unit([1, 1], 2)
        xor = lambda a, b: threshold_unit([1, -1], 1)(either(a, b), both(a, b))
        self.assertEqual([xor(a, b) for a in (0, 1) for b in (0, 1)], [0, 1, 1, 0])

    def test_perceptron_learns_and_or_but_never_xor(self):
        X = [[0, 0], [0, 1], [1, 0], [1, 1]]
        self.assertTrue(Perceptron().fit(X, [0, 0, 0, 1]).converged_)
        self.assertTrue(Perceptron().fit(X, [0, 1, 1, 1]).converged_)
        model = Perceptron(epochs=2000).fit(X, [0, 1, 1, 0])
        self.assertFalse(model.converged_)
        self.assertNotEqual(model.predict(X), [0, 1, 1, 0])

    def test_hebbian_memory_repairs_a_damaged_pattern(self):
        rng = random.Random(1)
        patterns = [[rng.choice((-1, 1)) for _ in range(64)] for _ in range(3)]
        memory = HebbianMemory().fit(patterns)
        for p in patterns:
            damaged = list(p)
            for i in rng.sample(range(64), 8):
                damaged[i] = -damaged[i]
            self.assertEqual(memory.recall(damaged), p)

    def test_reinforcement_shortens_the_route(self):
        maze = {"a": {"l": "a", "r": "b"}, "b": {"l": "a", "r": "c"}, "c": {"l": "b", "r": "d"}, "d": {"l": "c", "r": "goal"}}
        learner = MazeReinforcer(maze, "goal", seed=0)
        fresh = MazeReinforcer(maze, "goal", seed=0)
        before = sum(fresh.run("a", learn=False) for _ in range(300)) / 300
        learner.train("a", 300)
        after = sum(learner.run("a", learn=False) for _ in range(300)) / 300
        self.assertGreater(before, 12)          # a blind walk wanders
        self.assertLess(after, 5)               # the shortest route is 4 steps


class Ashby(unittest.TestCase):
    def test_finds_stability_by_blind_rewiring_and_again_after_disturbance(self):
        settled = 0
        for seed in range(10):
            machine = Homeostat(seed=seed)
            first = machine.run(steps=60000)
            if not first["stable"]:
                continue
            machine.disturb()
            second = machine.run(steps=60000)
            settled += second["stable"]
        self.assertGreaterEqual(settled, 9)

    def test_some_machines_need_rewiring(self):
        self.assertGreater(sum(Homeostat(seed=s).run(60000)["rewirings"] for s in range(10)), 10)


class More(unittest.TestCase):
    def test_classic_theorems(self):
        from dartmouth_models import prove
        for theorem in ("p | ~p", "(p -> q) -> (~q -> ~p)", "((p -> q) -> p) -> p", "~(p & q) <-> (~p | ~q)",
                        "(p -> (q -> r)) -> ((p -> q) -> (p -> r))", "(p <-> q) <-> (q <-> p)"):
            self.assertTrue(prove(theorem).proved, theorem)
        self.assertTrue(prove("r", assumptions=["p -> q", "q -> r", "p"]).proved)

    def test_non_theorems_come_with_a_countermodel(self):
        from dartmouth_models import evaluate, parse_formula, prove
        for formula in ("p -> q", "(p -> q) -> (q -> p)", "p & ~p", "(p | q) -> (p & q)"):
            result = prove(formula)
            self.assertFalse(result.proved)
            self.assertFalse(evaluate(parse_formula(formula), result.countermodel))

    def test_agrees_with_truth_tables_on_random_formulas(self):
        import itertools
        from dartmouth_models import evaluate, prove
        from dartmouth_models.more import atoms
        rng = random.Random(7)

        def build(depth):
            if depth == 0 or rng.random() < 0.25:
                return ("atom", rng.choice("pqrs"))
            kind = rng.choice(["not", "and", "or", "imp", "iff"])
            return ("not", build(depth - 1)) if kind == "not" else (kind, build(depth - 1), build(depth - 1))

        proved = 0
        for _ in range(400):
            formula = build(4)
            names = sorted(atoms(formula))
            tautology = all(evaluate(formula, dict(zip(names, values)))
                            for values in itertools.product((False, True), repeat=len(names)))
            result = prove(formula)
            self.assertEqual(result.proved, tautology)
            if not tautology:
                self.assertFalse(evaluate(formula, result.countermodel))
            proved += tautology
        self.assertGreater(proved, 10)

    def test_syntax_errors(self):
        from dartmouth_models import prove
        for bad in ("p ->", "(p & q", "p q", "& p"):
            with self.assertRaises(SyntaxError):
                prove(bad)


class Holland(unittest.TestCase):
    def test_solves_one_max_and_a_deceptive_target(self):
        best, fit = genetic_search(sum, length=40, generations=150)
        self.assertGreaterEqual(fit, 39)
        target = [random.Random(5).randrange(2) for _ in range(30)]
        best, fit = genetic_search(lambda b: sum(x == y for x, y in zip(b, target)), length=30, generations=150)
        self.assertGreaterEqual(fit, 29)


if __name__ == "__main__":
    unittest.main()
