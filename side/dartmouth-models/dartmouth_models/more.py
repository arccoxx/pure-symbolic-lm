"""Trenchard More: deciding propositional logic by deduction.

More came to Dartmouth working on how hard deductive decisions are and later
wrote on natural deduction. This is not a reconstruction of his program. It is
a complete prover for propositional logic in the same spirit: break the goal
down by the rule for its main connective until only atoms are left. It returns
a proof you can read or, when the formula is not a theorem, the assignment
that makes it false.

    prove("(p -> q) -> (~q -> ~p)")        -> Result(proved=True, ...)
    prove("p -> q").countermodel            -> {'p': True, 'q': False}
    print(prove("p | ~p").proof)

Syntax: atoms are names; ~ not, & and, | or, -> implies, <-> iff; parentheses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_TOKEN = re.compile(r"\s*(<->|->|[()~&|]|[A-Za-z_][A-Za-z_0-9]*)")


def parse_formula(text: str):
    tokens, position = [], 0
    while position < len(text):
        if text[position:].strip() == "":
            break
        match = _TOKEN.match(text, position)
        if not match:
            raise SyntaxError(f"cannot read formula at: {text[position:]!r}")
        tokens.append(match.group(1)); position = match.end()
    index = 0

    def peek():
        return tokens[index] if index < len(tokens) else None

    def take(expected=None):
        nonlocal index
        token = peek()
        if token is None or (expected and token != expected):
            raise SyntaxError(f"expected {expected or 'more input'}, found {token!r}")
        index += 1
        return token

    def iff():
        left = implies()
        while peek() == "<->":
            take(); left = ("iff", left, implies())
        return left

    def implies():
        left = either()
        if peek() == "->":
            take(); return ("imp", left, implies())           # right-associative
        return left

    def either():
        left = both()
        while peek() == "|":
            take(); left = ("or", left, both())
        return left

    def both():
        left = unary()
        while peek() == "&":
            take(); left = ("and", left, unary())
        return left

    def unary():
        token = peek()
        if token == "~":
            take(); return ("not", unary())
        if token == "(":
            take(); inner = iff(); take(")"); return inner
        if token is None or not re.match(r"[A-Za-z_]", token):
            raise SyntaxError(f"expected a formula, found {token!r}")
        return ("atom", take())

    tree = iff()
    if peek() is not None:
        raise SyntaxError(f"unexpected {peek()!r}")
    return tree


def show(f) -> str:
    kind = f[0]
    if kind == "atom":
        return f[1]
    if kind == "not":
        return "~" + show(f[1])
    symbol = {"and": "&", "or": "|", "imp": "->", "iff": "<->"}[kind]
    return f"({show(f[1])} {symbol} {show(f[2])})"


def evaluate(f, assignment: dict) -> bool:
    kind = f[0]
    if kind == "atom":
        return bool(assignment[f[1]])
    if kind == "not":
        return not evaluate(f[1], assignment)
    a, b = evaluate(f[1], assignment), evaluate(f[2], assignment)
    return {"and": a and b, "or": a or b, "imp": (not a) or b, "iff": a == b}[kind]


def atoms(f) -> set:
    return {f[1]} if f[0] == "atom" else set().union(*(atoms(part) for part in f[1:]))


@dataclass
class Result:
    proved: bool
    proof: str = ""
    countermodel: dict | None = None
    steps: int = 0
    lines: list = field(default_factory=list, repr=False)


def _search(known, goals, depth, out, counter):
    """Sequent ``known |- goals``: true when the formulas in ``known`` together force one of ``goals``."""
    counter[0] += 1
    line = "  " * depth + ", ".join(show(f) for f in known) + "  |-  " + ", ".join(show(f) for f in goals)
    for i, f in enumerate(known):
        if f[0] == "atom":
            continue
        rest = known[:i] + known[i + 1:]
        kind = f[0]
        if kind == "not":
            out.append(line + "    [not, left]")
            return _search(rest, goals + [f[1]], depth + 1, out, counter)
        if kind == "and":
            out.append(line + "    [and, left]")
            return _search(rest + [f[1], f[2]], goals, depth + 1, out, counter)
        if kind == "or":
            out.append(line + "    [or, left: two cases]")
            first = _search(rest + [f[1]], goals, depth + 1, out, counter)
            return first if first is not None else _search(rest + [f[2]], goals, depth + 1, out, counter)
        if kind == "imp":
            out.append(line + "    [implies, left: two cases]")
            first = _search(rest, goals + [f[1]], depth + 1, out, counter)
            return first if first is not None else _search(rest + [f[2]], goals, depth + 1, out, counter)
        if kind == "iff":
            out.append(line + "    [iff, left: two cases]")
            first = _search(rest + [f[1], f[2]], goals, depth + 1, out, counter)
            return first if first is not None else _search(rest, goals + [f[1], f[2]], depth + 1, out, counter)
    for i, f in enumerate(goals):
        if f[0] == "atom":
            continue
        rest = goals[:i] + goals[i + 1:]
        kind = f[0]
        if kind == "not":
            out.append(line + "    [not, right]")
            return _search(known + [f[1]], rest, depth + 1, out, counter)
        if kind == "or":
            out.append(line + "    [or, right]")
            return _search(known, rest + [f[1], f[2]], depth + 1, out, counter)
        if kind == "imp":
            out.append(line + "    [implies, right: assume the left side]")
            return _search(known + [f[1]], rest + [f[2]], depth + 1, out, counter)
        if kind == "and":
            out.append(line + "    [and, right: two goals]")
            first = _search(known, rest + [f[1]], depth + 1, out, counter)
            return first if first is not None else _search(known, rest + [f[2]], depth + 1, out, counter)
        if kind == "iff":
            out.append(line + "    [iff, right: two goals]")
            first = _search(known + [f[1]], rest + [f[2]], depth + 1, out, counter)
            return first if first is not None else _search(known + [f[2]], rest + [f[1]], depth + 1, out, counter)
    # only atoms left
    left = {f[1] for f in known}
    right = {f[1] for f in goals}
    if left & right:
        out.append(line + "    [closed: " + sorted(left & right)[0] + " on both sides]")
        return None
    out.append(line + "    [open: this branch fails]")
    return {**{a: True for a in left}, **{a: False for a in right}}


def prove(formula, assumptions=()) -> Result:
    """Decide whether ``formula`` follows from ``assumptions`` (strings or parsed formulas)."""
    goal = parse_formula(formula) if isinstance(formula, str) else formula
    known = [parse_formula(a) if isinstance(a, str) else a for a in assumptions]
    lines, counter = [], [0]
    failure = _search(known, [goal], 0, lines, counter)
    if failure is None:
        return Result(True, "\n".join(lines), None, counter[0], lines)
    names = atoms(goal).union(*(atoms(a) for a in known)) if known else atoms(goal)
    model = {name: failure.get(name, False) for name in sorted(names)}
    return Result(False, "", model, counter[0], lines)
