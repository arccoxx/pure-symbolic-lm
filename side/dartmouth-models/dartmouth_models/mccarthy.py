"""John McCarthy: Lisp. An evaluator for the language of "Recursive Functions of Symbolic Expressions" (1960).

    lisp("(car (quote (a b c)))")                 -> 'a'
    lisp("((label fact (lambda (n) (cond ((eq n 0) 1) (t (* n (fact (- n 1))))))) 5)")  -> 120

Special forms: quote, cond, lambda, label, define. Primitives: atom, eq, car,
cdr, cons, and integer + - * < for convenience. Lists are Python lists, the
empty list is false, the atom t is true.
"""

from __future__ import annotations


def parse(text: str):
    tokens = text.replace("(", " ( ").replace(")", " ) ").replace("'", " ' ").split()
    position = 0

    def read():
        nonlocal position
        if position >= len(tokens):
            raise SyntaxError("unexpected end of input")
        token = tokens[position]; position += 1
        if token == "(":
            items = []
            while position < len(tokens) and tokens[position] != ")":
                items.append(read())
            if position >= len(tokens):
                raise SyntaxError("missing )")
            position += 1
            return items
        if token == ")":
            raise SyntaxError("unexpected )")
        if token == "'":
            return ["quote", read()]
        try:
            return int(token)
        except ValueError:
            return token

    forms = []
    while position < len(tokens):
        forms.append(read())
    return forms


def _truth(value):
    return "t" if value else []


class Lisp:
    def __init__(self):
        self.globals: dict = {"t": "t", "nil": []}

    def eval(self, x, env=None):
        env = env or {}
        while True:
            if isinstance(x, int):
                return x
            if isinstance(x, str):
                if x in env:
                    return env[x]
                if x in self.globals:
                    return self.globals[x]
                raise NameError(f"unbound symbol {x}")
            if not x:
                return []
            head = x[0]
            if head == "quote":
                return x[1]
            if head == "cond":
                for test, branch in x[1:]:
                    if self.eval(test, env) != []:
                        x = branch
                        break
                else:
                    return []
                continue
            if head == "lambda":
                return ("closure", x[1], x[2], env, None)
            if head == "label":
                return ("closure", x[2][1], x[2][2], env, x[1])
            if head == "define":
                self.globals[x[1]] = self.eval(x[2], env)
                return x[1]
            if isinstance(head, str) and head in _PRIMITIVES and head not in env and head not in self.globals:
                return _PRIMITIVES[head](*[self.eval(a, env) for a in x[1:]])
            fn = self.eval(head, env)
            args = [self.eval(a, env) for a in x[1:]]
            if not (isinstance(fn, tuple) and fn[0] == "closure"):
                raise TypeError(f"not a function: {head}")
            _, params, body, closed, name = fn
            if len(params) != len(args):
                raise TypeError(f"expected {len(params)} arguments, got {len(args)}")
            env = dict(closed)
            if name:
                env[name] = fn
            env.update(zip(params, args))
            x = body                      # loop instead of recursing: tail calls cost no stack

    def run(self, text: str):
        result = None
        for form in parse(text):
            result = self.eval(form)
        return result


def _car(x):
    if not isinstance(x, list) or not x:
        raise TypeError("car of a non-list or empty list")
    return x[0]


def _cdr(x):
    if not isinstance(x, list) or not x:
        raise TypeError("cdr of a non-list or empty list")
    return x[1:]


_PRIMITIVES = {
    "atom": lambda x: _truth(not isinstance(x, list) or x == []),
    "eq": lambda a, b: _truth(a == b and (not isinstance(a, list) or a == [])),
    "car": _car,
    "cdr": _cdr,
    "cons": lambda a, b: [a] + (b if isinstance(b, list) else [b]),
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "<": lambda a, b: _truth(a < b),
}


def lisp(text: str):
    """Evaluate Lisp source and return the value of the last form."""
    return Lisp().run(text)
