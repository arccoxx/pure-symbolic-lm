"""John Holland: the genetic algorithm.

Holland worked in Rochester's group at IBM on the 1956 neural simulations and
was invited to Dartmouth but did not attend. The genetic algorithm came later
(1975). It is here because it finishes a thought that was in the room:
Selfridge's demons that are bred and discarded by their worth.

    best, fitness = genetic_search(fitness_fn, length=40, generations=120)
"""

from __future__ import annotations

import random


def genetic_search(fitness, length: int, population: int = 60, generations: int = 100, mutation: float | None = None,
                   seed: int = 0):
    """Maximise ``fitness(bits)`` over bit lists of the given length. Returns (best bits, best fitness)."""
    rng = random.Random(seed)
    mutation = 1.0 / length if mutation is None else mutation
    people = [[rng.randrange(2) for _ in range(length)] for _ in range(population)]
    best, best_fit = None, None
    for _ in range(generations):
        scored = [(fitness(p), p) for p in people]
        top = max(scored, key=lambda s: s[0])
        if best_fit is None or top[0] > best_fit:
            best_fit, best = top[0], list(top[1])

        def pick():
            a, b = rng.choice(scored), rng.choice(scored)          # tournament of two
            return a[1] if a[0] >= b[0] else b[1]

        children = [list(best)]                                    # keep the best one unchanged
        while len(children) < population:
            mother, father = pick(), pick()
            cut = rng.randrange(1, length)
            child = mother[:cut] + father[cut:]
            children.append([bit ^ (rng.random() < mutation) for bit in child])
        people = children
    return best, best_fit
