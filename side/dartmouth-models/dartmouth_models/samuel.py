"""Arthur Samuel: a program that learns a game by playing itself (checkers, 1952-59).

Two of his ideas, on a game small enough to check exhaustively:

- rote learning: remember every position met and the value found for it;
- backing up: move a position's stored value toward the value of the position
  that followed it, so knowledge of how games end spreads back to the opening.

``SelfPlayLearner`` works on any game given as three functions. Tic-tac-toe
is included as ``TicTacToe``.
"""

from __future__ import annotations

import random


class TicTacToe:
    start = (" ",) * 9
    LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

    @staticmethod
    def player(state) -> str:
        return "X" if state.count("X") == state.count("O") else "O"

    @classmethod
    def winner(cls, state):
        for a, b, c in cls.LINES:
            if state[a] != " " and state[a] == state[b] == state[c]:
                return state[a]
        return "draw" if " " not in state else None

    @classmethod
    def moves(cls, state):
        return [] if cls.winner(state) else [i for i, v in enumerate(state) if v == " "]

    @classmethod
    def apply(cls, state, move):
        board = list(state); board[move] = cls.player(state)
        return tuple(board)

    @classmethod
    def result(cls, state) -> float:
        """Final value from X's side: 1 win, 0 loss, 0.5 draw."""
        return {"X": 1.0, "O": 0.0, "draw": 0.5}[cls.winner(state)]


class SelfPlayLearner:
    def __init__(self, game=TicTacToe, rate: float = 0.3, explore: float = 0.15, seed: int = 0):
        self.game, self.rate, self.explore = game, rate, explore
        self.rng = random.Random(seed)
        self.value: dict = {}                      # the rote memory: position -> estimated value for X

    def _value(self, state) -> float:
        if not self.game.moves(state):
            return self.game.result(state)
        return self.value.get(state, 0.5)

    def choose(self, state, explore: float = 0.0):
        moves = self.game.moves(state)
        if explore and self.rng.random() < explore:
            return self.rng.choice(moves)
        x_to_move = self.game.player(state) == "X"
        scored = [(self._value(self.game.apply(state, m)), m) for m in moves]
        best = max(v for v, _ in scored) if x_to_move else min(v for v, _ in scored)
        return self.rng.choice([m for v, m in scored if v == best])

    def train(self, games: int = 20000):
        for _ in range(games):
            state = self.game.start
            while self.game.moves(state):
                move = self.choose(state, self.explore)
                nxt = self.game.apply(state, move)
                # back up along the best line, not along an exploratory blunder
                best = self.game.apply(state, self.choose(state))
                target = self._value(best)
                self.value[state] = self._value(state) + self.rate * (target - self._value(state))
                state = nxt
        return self

    def play_against_random(self, games: int = 1000, as_player: str = "X", seed: int = 1) -> dict:
        rng = random.Random(seed)
        tally = {"win": 0, "draw": 0, "loss": 0}
        for _ in range(games):
            state = self.game.start
            while self.game.moves(state):
                mine = self.game.player(state) == as_player
                state = self.game.apply(state, self.choose(state) if mine else rng.choice(self.game.moves(state)))
            outcome = self.game.winner(state)
            tally["draw" if outcome == "draw" else "win" if outcome == as_player else "loss"] += 1
        return tally
