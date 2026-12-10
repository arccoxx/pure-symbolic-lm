"""Oliver Selfridge: Pandemonium (1959), pattern recognition by a crowd of simple detectors.

Feature demons each look for one thing in the input and shout as loudly as
they find it. One cognitive demon per class listens to all of them with its
own weights. The decision demon picks the loudest cognitive demon. Learning
adjusts the weights after each mistake.

    model = Pandemonium(features=[f1, f2, ...]).fit(inputs, labels)
    model.predict(new_inputs)

``grid_features(width, height)`` makes the feature demons Selfridge described
for character grids: row counts, column counts and local strokes.
"""

from __future__ import annotations

import random


def grid_features(width: int, height: int):
    features = []
    for r in range(height):
        features.append(lambda g, r=r: sum(g[r * width + c] for c in range(width)) / width)
    for c in range(width):
        features.append(lambda g, c=c: sum(g[r * width + c] for r in range(height)) / height)
    for r in range(height - 1):
        for c in range(width - 1):
            features.append(lambda g, r=r, c=c: (g[r * width + c] + g[r * width + c + 1] +
                                                 g[(r + 1) * width + c] + g[(r + 1) * width + c + 1]) / 4)
    features.append(lambda g: 1.0)
    return features


class Pandemonium:
    def __init__(self, features, epochs: int = 40, rate: float = 0.2, seed: int = 0):
        self.features, self.epochs, self.rate, self.seed = list(features), epochs, rate, seed

    def shouts(self, x) -> list[float]:
        return [float(f(x)) for f in self.features]

    def fit(self, inputs, labels):
        rng = random.Random(self.seed)
        self.classes_ = sorted(set(labels), key=repr)
        self.weights_ = {c: [0.0] * len(self.features) for c in self.classes_}
        heard = [self.shouts(x) for x in inputs]
        order = list(range(len(heard)))
        for _ in range(self.epochs):
            rng.shuffle(order)
            mistakes = 0
            for i in order:
                guess = self._loudest(heard[i])
                if guess != labels[i]:
                    mistakes += 1
                    for k, value in enumerate(heard[i]):
                        self.weights_[labels[i]][k] += self.rate * value
                        self.weights_[guess][k] -= self.rate * value
            if not mistakes:
                break
        return self

    def _loudest(self, shouts):
        return max(self.classes_, key=lambda c: sum(w * s for w, s in zip(self.weights_[c], shouts)))

    def predict(self, inputs) -> list:
        return [self._loudest(self.shouts(x)) for x in inputs]

    def score(self, inputs, labels) -> float:
        return sum(p == t for p, t in zip(self.predict(inputs), labels)) / len(labels)

    def worth(self) -> list[float]:
        """How much each feature demon matters: Selfridge's basis for discarding and breeding demons."""
        return [sum(abs(self.weights_[c][k]) for c in self.classes_) for k in range(len(self.features))]
