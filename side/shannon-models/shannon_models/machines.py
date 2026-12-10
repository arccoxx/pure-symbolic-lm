"""Shannon's machines: relay circuits, the mind-reading machine, the maze mouse, game search.

- ``series`` / ``parallel`` / ``Contact``: relay circuits as Boolean algebra
  (master's thesis, 1937).
- ``MindReader``: the penny-matching machine (1953), after Hagelbarger. It
  remembers what the player did after each of eight situations and bets on a
  repeat when the player has done the same thing twice.
- ``Theseus``: the maze-solving mouse (1950). Explore by trial and error,
  remember the exit that worked for each square, then run straight to the goal.
- ``minimax``: the game-tree search of "Programming a Computer for Playing
  Chess" (1950), type A, with a depth limit and an evaluation function.
"""

from __future__ import annotations

import itertools
import random


class Contact:
    """A switch. Combine with ``series`` (AND), ``parallel`` (OR) and ``~`` (the break contact, NOT)."""

    def __init__(self, fn, text):
        self.fn, self.text = fn, text

    def __call__(self, **inputs) -> bool:
        return bool(self.fn(inputs))

    def __invert__(self):
        return Contact(lambda i: not self.fn(i), f"{self.text}'")

    def __repr__(self):
        return self.text


def switch(name: str) -> Contact:
    return Contact(lambda i: i[name], name)


def series(*parts: Contact) -> Contact:
    return Contact(lambda i: all(p.fn(i) for p in parts), "(" + " . ".join(p.text for p in parts) + ")")


def parallel(*parts: Contact) -> Contact:
    return Contact(lambda i: any(p.fn(i) for p in parts), "(" + " + ".join(p.text for p in parts) + ")")


def equivalent(a: Contact, b: Contact, names) -> bool:
    """Do two circuits conduct for exactly the same switch settings?"""
    names = list(names)
    return all(a(**dict(zip(names, values))) == b(**dict(zip(names, values)))
               for values in itertools.product((False, True), repeat=len(names)))


class MindReader:
    """Predict a person's next 0/1 choice.

        machine = MindReader()
        guess = machine.predict()
        machine.update(actual_choice)
    """

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.memory: dict = {}          # situation -> [what the player did last time (same/different), did it twice running]
        self.plays: list[int] = []
        self.wins: list[bool] = []      # player's wins (machine guessed wrong)
        self.score = [0, 0]             # machine, player
        self._guess = None

    def _situation(self):
        if len(self.plays) < 2 or len(self.wins) < 2:
            return None
        return (self.wins[-2], self.plays[-1] == self.plays[-2], self.wins[-1])

    def predict(self) -> int:
        situation = self._situation()
        entry = self.memory.get(situation) if situation is not None else None
        if entry is None:
            self._guess = self.rng.randrange(2)
        else:
            same, twice = entry
            likely = self.plays[-1] if same else 1 - self.plays[-1]
            self._guess = likely if (twice or self.rng.random() < 0.5) else 1 - likely
        return self._guess

    def update(self, choice: int) -> None:
        if self._guess is None:
            self.predict()
        situation = self._situation()
        if situation is not None:
            same = choice == self.plays[-1]
            previous = self.memory.get(situation)
            self.memory[situation] = [same, previous is not None and previous[0] == same]
        correct = self._guess == choice
        self.score[0 if correct else 1] += 1
        self.plays.append(int(choice))
        self.wins.append(not correct)
        self._guess = None


class Theseus:
    """A mouse in a grid maze. ``walls`` is a set of frozenset({cell_a, cell_b}) pairs that are blocked."""

    MOVES = [(0, -1), (1, 0), (0, 1), (-1, 0)]      # north, east, south, west

    def __init__(self, width: int, height: int, walls=()):
        self.width, self.height = width, height
        self.walls = {frozenset(w) for w in walls}
        self.memory: dict = {}                       # square -> direction that led onward last time

    def _open(self, cell, move):
        nxt = (cell[0] + move[0], cell[1] + move[1])
        if not (0 <= nxt[0] < self.width and 0 <= nxt[1] < self.height):
            return None
        return None if frozenset((cell, nxt)) in self.walls else nxt

    def explore(self, start, goal, max_steps: int = 100000) -> int:
        """Trial and error: at each square try the next direction clockwise from the one last tried. Returns steps taken."""
        self.memory = {}
        cell, steps = start, 0
        last_tried: dict = {}
        came_from = None
        while cell != goal and steps < max_steps:
            begin = (last_tried.get(cell, -1) + 1) % 4
            for k in range(4):
                direction = (begin + k) % 4
                nxt = self._open(cell, self.MOVES[direction])
                last_tried[cell] = direction
                if nxt is not None and (nxt != came_from or k == 3):
                    break
            else:
                nxt = None
            if nxt is None:
                nxt = came_from
                direction = next(d for d in range(4) if self._open(cell, self.MOVES[d]) == nxt)
            self.memory[cell] = direction
            came_from, cell = cell, nxt
            steps += 1
        if cell != goal:
            raise RuntimeError("goal not reached within max_steps")
        return steps

    def run(self, start, goal) -> list:
        """Follow memory from ``start``. After ``explore`` this goes to the goal with no wrong turns left in it."""
        path, cell, seen = [start], start, set()
        while cell != goal:
            if cell in seen or cell not in self.memory:
                raise RuntimeError("memory does not lead to the goal from here; explore from this square first")
            seen.add(cell)
            cell = self._open(cell, self.MOVES[self.memory[cell]])
            path.append(cell)
        return path


def minimax(state, depth: int, moves, apply, evaluate, maximising: bool = True):
    """Depth-limited game-tree search. Returns (value, best move or None).

    ``moves(state)`` lists legal moves (empty at the end of the game), ``apply(state, move)`` returns the next
    state, ``evaluate(state)`` scores a position from the maximising player's side.
    """
    options = moves(state)
    if depth == 0 or not options:
        return evaluate(state), None
    best_value, best_move = None, None
    for move in options:
        value, _ = minimax(apply(state, move), depth - 1, moves, apply, evaluate, not maximising)
        if best_value is None or (value > best_value if maximising else value < best_value):
            best_value, best_move = value, move
    return best_value, best_move
