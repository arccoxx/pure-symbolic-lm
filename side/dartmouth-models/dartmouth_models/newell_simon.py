"""Allen Newell and Herbert Simon: means-ends analysis, the method of the General Problem Solver (1957-59).

Find a difference between where you are and where you want to be, pick an
operator that removes it, and make achieving that operator's preconditions a
sub-goal.

    solver = GPS([Operator("walk", needs={"at door"}, adds={"at table"}, removes={"at door"}), ...])
    solver.solve(start={"at door"}, goals={"has bananas"})   -> list of operator names, or None

The Logic Theorist (the program they brought to Dartmouth in 1956) is not
reimplemented here.
"""

from __future__ import annotations


class Operator:
    def __init__(self, name: str, needs=(), adds=(), removes=()):
        self.name, self.needs, self.adds, self.removes = name, set(needs), set(adds), set(removes)

    def __repr__(self):
        return f"Operator({self.name!r})"


class GPS:
    def __init__(self, operators, max_depth: int = 30):
        self.operators, self.max_depth = list(operators), max_depth

    def solve(self, start, goals):
        result = self._achieve_all(frozenset(start), list(goals), [], 0)
        return None if result is None else result[1]

    def _achieve_all(self, state, goals, stack, depth):
        plan = []
        for goal in goals:
            result = self._achieve(state, goal, stack, depth)
            if result is None:
                return None
            state, steps = result
            plan += steps
        if not all(goal in state for goal in goals):       # a later goal undid an earlier one
            return None
        return state, plan

    def _achieve(self, state, goal, stack, depth):
        if goal in state:
            return state, []
        if goal in stack or depth > self.max_depth:        # already trying to achieve this: do not loop
            return None
        for operator in self.operators:
            if goal not in operator.adds:
                continue
            result = self._achieve_all(state, sorted(operator.needs), stack + [goal], depth + 1)
            if result is None:
                continue
            ready, steps = result
            after = frozenset((ready - operator.removes) | operator.adds)
            return after, steps + [operator.name]
        return None
