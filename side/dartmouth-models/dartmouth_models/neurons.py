"""The neural-net side of Dartmouth: McCulloch, Minsky, Rochester.

- ``threshold_unit``: the McCulloch-Pitts neuron (1943). Fires when the
  weighted sum of its inputs reaches a threshold. Any Boolean function is a
  network of these.
- ``Perceptron``: Rosenblatt's learning rule (he was not at Dartmouth). It is
  here for the result Minsky proved with Papert in 1969: one layer learns AND
  and OR and can never learn XOR. ``Perceptron.fit`` reports whether it converged.
- ``HebbianMemory``: Hebb's rule, units that fire together wire together,
  which Rochester's group at IBM simulated in 1956. Stored patterns are
  recalled from damaged copies.
- ``MazeReinforcer``: the idea of Minsky's SNARC (1951): choices that were
  followed by reward become more probable.
"""

from __future__ import annotations

import random


def threshold_unit(weights, threshold):
    return lambda *inputs: int(sum(w * x for w, x in zip(weights, inputs)) >= threshold)


class Perceptron:
    def __init__(self, epochs: int = 100, rate: float = 1.0):
        self.epochs, self.rate = epochs, rate

    def fit(self, X, y):
        self.weights_ = [0.0] * (len(X[0]) + 1)
        self.converged_ = False
        for _ in range(self.epochs):
            mistakes = 0
            for row, target in zip(X, y):
                error = target - self._fire(row)
                if error:
                    mistakes += 1
                    self.weights_[0] += self.rate * error
                    for k, v in enumerate(row):
                        self.weights_[k + 1] += self.rate * error * v
            if not mistakes:
                self.converged_ = True
                break
        return self

    def _fire(self, row) -> int:
        return int(self.weights_[0] + sum(w * v for w, v in zip(self.weights_[1:], row)) > 0)

    def predict(self, X) -> list[int]:
        return [self._fire(row) for row in X]


class HebbianMemory:
    """Patterns are lists of +1/-1."""

    def fit(self, patterns):
        n = len(patterns[0])
        self.n = n
        self.weights_ = [[0.0] * n for _ in range(n)]
        for p in patterns:
            for i in range(n):
                for j in range(n):
                    if i != j:
                        self.weights_[i][j] += p[i] * p[j] / n
        return self

    def recall(self, pattern, sweeps: int = 10) -> list[int]:
        state = list(pattern)
        for _ in range(sweeps):
            changed = False
            for i in range(self.n):
                drive = sum(self.weights_[i][j] * state[j] for j in range(self.n))
                new = 1 if drive >= 0 else -1
                if new != state[i]:
                    state[i], changed = new, True
            if not changed:
                break
        return state


class MazeReinforcer:
    """``maze[state]`` maps each action to the next state. Reaching ``goal`` is the reward."""

    def __init__(self, maze: dict, goal, boost: float = 1.0, seed: int = 0):
        self.maze, self.goal, self.boost = maze, goal, boost
        self.rng = random.Random(seed)
        self.strength = {s: {a: 1.0 for a in actions} for s, actions in maze.items()}

    def run(self, start, max_steps: int = 200, learn: bool = True) -> int:
        """One trial. Returns the number of steps taken (max_steps if the goal was not reached)."""
        state, trail = start, []
        for step in range(1, max_steps + 1):
            actions = self.strength[state]
            action = self.rng.choices(list(actions), list(actions.values()))[0]
            trail.append((state, action))
            state = self.maze[state][action]
            if state == self.goal:
                if learn:
                    credit = self.boost
                    for s, a in reversed(trail):          # recent choices get the most credit
                        self.strength[s][a] += credit
                        credit *= 0.8
                return step
        return max_steps

    def train(self, start, trials: int = 300):
        return [self.run(start) for _ in range(trials)]
