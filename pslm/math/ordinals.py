"""Ordinal arithmetic below epsilon_0, in Cantor normal form.

Comparison, addition, multiplication, and exponentiation of omega dispatch
through the rule list in ``data/math/ordinal_rules.json``. A term that
mentions epsilon_0, or a case the loaded rules do not cover, is unknown.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


def rules_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "math" / "ordinal_rules.json"


@dataclass
class OrdinalResult:
    status: str
    value: tuple | None
    trace: list[str]
    text: str = ""


def _tokenize(expr: str) -> list:
    text = expr.replace(" ", "")
    tokens = []
    index = 0
    while index < len(text):
        char = text[index]
        if char in "+*^()":
            tokens.append(char)
            index += 1
            continue
        if char.isdigit():
            end = index + 1
            while end < len(text) and text[end].isdigit():
                end += 1
            tokens.append(int(text[index:end]))
            index = end
            continue
        if text.startswith("epsilon_0", index) or text.startswith("epsilon", index):
            if text.startswith("epsilon_0", index):
                tokens.append("epsilon_0")
                index += len("epsilon_0")
            else:
                tokens.append("epsilon")
                index += len("epsilon")
            continue
        if text.startswith("omega", index):
            tokens.append("omega")
            index += len("omega")
            continue
        raise ValueError(text[index:])
    return tokens


def _parse(expr: str):
    tokens = _tokenize(expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def eat():
        nonlocal pos
        token = tokens[pos]
        pos += 1
        return token

    def parse_expr():
        node = parse_term()
        while peek() == "+":
            eat()
            node = ("add", node, parse_term())
        return node

    def parse_term():
        node = parse_factor()
        while peek() == "*":
            eat()
            node = ("mul", node, parse_factor())
        return node

    def parse_factor():
        node = parse_primary()
        if peek() == "^":
            eat()
            return ("exp", node, parse_factor())
        return node

    def parse_primary():
        token = peek()
        if token == "(":
            eat()
            node = parse_expr()
            if peek() != ")":
                raise ValueError("unclosed")
            eat()
            return node
        if token == "omega":
            eat()
            return ("omega",)
        if token in {"epsilon_0", "epsilon"}:
            eat()
            return ("epsilon",)
        if isinstance(token, int):
            eat()
            return ("nat", token)
        raise ValueError(token)

    tree = parse_expr()
    if pos != len(tokens):
        raise ValueError("trailing")
    return tree


def nat(number: int):
    if number < 0:
        return None
    if number == 0:
        return ()
    return (((), number),)


def omega():
    return ((nat(1), 1),)


class OrdinalEngine:
    def __init__(self, rules: list[dict]):
        self.rules = list(rules)
        self.by_op: dict[str, list[dict]] = {}
        for rule in self.rules:
            self.by_op.setdefault(rule["op"], []).append(rule)

    @classmethod
    def load(cls, path: Path | None = None) -> OrdinalEngine:
        src = Path(path) if path else rules_path()
        payload = json.loads(src.read_text(encoding="utf-8"))
        return cls(payload["rules"])

    def rule_ids(self) -> list[str]:
        return [rule["id"] for rule in self.rules]

    def evaluate(self, expr: str) -> OrdinalResult:
        trace: list[str] = []
        try:
            tree = _parse(expr)
        except ValueError:
            return OrdinalResult("unknown", None, trace, expr)
        value = self._eval(tree, trace)
        if not isinstance(value, tuple):
            return OrdinalResult("unknown", None, trace, expr)
        return OrdinalResult("ok", value, trace, expr)

    def _eval(self, node, trace: list[str]):
        kind = node[0]
        if kind == "epsilon":
            self._mark("guard", "epsilon", trace)
            return None
        if kind == "nat":
            return nat(node[1])
        if kind == "omega":
            return omega()
        if kind == "add":
            left = self._eval(node[1], trace)
            right = self._eval(node[2], trace)
            if left is None or right is None:
                return None
            return self.add(left, right, trace)
        if kind == "mul":
            left = self._eval(node[1], trace)
            right = self._eval(node[2], trace)
            if left is None or right is None:
                return None
            return self.mul(left, right, trace)
        if kind == "exp":
            base = self._eval(node[1], trace)
            exponent = self._eval(node[2], trace)
            if base is None or exponent is None:
                return None
            return self.power(base, exponent, trace)
        return None

    def _mark(self, op: str, when: str, trace: list[str]) -> None:
        for rule in self.by_op.get(op, []):
            if rule["when"] == when:
                trace.append(rule["id"])
                return

    def compare(self, left, right) -> int:
        for rule in self.by_op.get("cmp", []):
            when = rule["when"]
            if when == "equal" and left == right:
                return 0
            if when == "left_zero" and left == () and right != ():
                return -1
            if when == "right_zero" and right == () and left != ():
                return 1
            if when == "both_positive" and left != () and right != ():
                return self._lex(left, right)
        raise RuntimeError("comparison rules did not cover this pair")

    def _lex(self, left, right) -> int:
        compared = self.compare(left[0][0], right[0][0])
        if compared != 0:
            return compared
        if left[0][1] != right[0][1]:
            return 1 if left[0][1] > right[0][1] else -1
        return self.compare(left[1:], right[1:])

    def add(self, left, right, trace: list[str]):
        for rule in self.by_op.get("add", []):
            if not self._add_when(rule["when"], left, right):
                continue
            trace.append(rule["id"])
            return self._add_action(rule["action"], left, right, trace)
        return None

    def _add_when(self, when: str, left, right) -> bool:
        if when == "right_zero":
            return right == ()
        if when == "left_zero":
            return left == ()
        if left == () or right == ():
            return False
        compared = self.compare(left[0][0], right[0][0])
        if when == "left_exp_gt":
            return compared > 0
        if when == "exp_eq":
            return compared == 0
        if when == "left_exp_lt":
            return compared < 0
        return False

    def _add_action(self, action: str, left, right, trace: list[str]):
        if action == "return_left":
            return left
        if action == "return_right":
            return right
        if action == "emit_left_and_recurse":
            rest = self.add(left[1:], right, trace)
            if rest is None:
                return None
            return (left[0],) + rest
        if action == "add_coefficients":
            # The right-hand leading term absorbs every lower left-hand term.
            return ((left[0][0], left[0][1] + right[0][1]),) + right[1:]
        return None

    def mul(self, left, right, trace: list[str]):
        for rule in self.by_op.get("mul", []):
            if not self._mul_when(rule["when"], left, right):
                continue
            trace.append(rule["id"])
            return self._mul_action(rule["action"], left, right, trace)
        return None

    def _mul_when(self, when: str, left, right) -> bool:
        if when == "either_zero":
            return left == () or right == ()
        if when == "right_multi":
            return left != () and len(right) > 1
        if when == "right_finite":
            return left != () and len(right) == 1 and right[0][0] == ()
        if when == "right_power":
            return left != () and len(right) == 1 and right[0][0] != ()
        return False

    def _mul_action(self, action: str, left, right, trace: list[str]):
        if action == "return_zero":
            return ()
        if action == "distribute":
            head = self.mul(left, right[:1], trace)
            tail = self.mul(left, right[1:], trace)
            if head is None or tail is None:
                return None
            return self.add(head, tail, trace)
        if action == "mul_finite":
            return self._mul_finite(left, right[0][1])
        if action == "mul_power":
            return self._mul_power(left, right[0][0], right[0][1], trace)
        return None

    def _mul_finite(self, left, number: int):
        if number == 0 or left == ():
            return ()
        if number == 1:
            return left
        if len(left) == 1 and left[0][0] == ():
            return nat(left[0][1] * number)
        exponent, coeff = left[0]
        return ((exponent, coeff * number),) + left[1:]

    def _is_finite(self, value) -> bool:
        return value == () or (len(value) == 1 and value[0][0] == ())

    def _mul_power(self, left, exponent, coeff: int, trace: list[str]):
        if self._is_finite(left):
            powered = self.omega_power(exponent, trace)
        else:
            summed = self.add(left[0][0], exponent, trace)
            if summed is None:
                return None
            powered = self.omega_power(summed, trace)
        if powered is None:
            return None
        if coeff == 1:
            return powered
        return self._mul_finite(powered, coeff)

    def omega_power(self, exponent, trace: list[str]):
        for rule in self.by_op.get("exp", []):
            if rule["when"] == "exp_zero" and exponent == ():
                trace.append(rule["id"])
                return nat(1)
            if rule["when"] == "exp_positive" and exponent != ():
                trace.append(rule["id"])
                return ((exponent, 1),)
        return None

    def power(self, base, exponent, trace: list[str]):
        if base == omega():
            return self.omega_power(exponent, trace)
        return None
