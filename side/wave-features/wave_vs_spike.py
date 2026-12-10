"""Do waves work as the nonlinearity, and do spike waves work too? A measured comparison.

Every model here has the same shape: project the input onto D random
directions, pass each projection through ONE fixed waveform, and fit a linear
readout in closed form (ridge regression). No hidden layer is trained and
there is no gradient descent. Only the waveform differs:

    sine     cos(w.x + b)                        random Fourier features (Rahimi and Recht 2007)
    spike    exp(k (cos(w.x + b) - 1)), k = 8     a periodic train of narrow pulses
    square   sign(cos(w.x + b))                  a square wave
    relu     max(0, w.x + b)                     the usual "neuron"
    none     w.x + b                             no nonlinearity (a linear model)

The frequency scale of w and the ridge strength are chosen per waveform on a
validation split, so each gets its own best setting. Scores are on a test split
that plays no part in any choice. Five seeds.

    python3 wave_vs_spike.py            # needs numpy; about a minute
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

WAVES = {
    "sine": lambda z: np.cos(z),
    "spike": lambda z: np.exp(8.0 * (np.cos(z) - 1.0)),
    "square": lambda z: np.sign(np.cos(z)),
    "relu": lambda z: np.maximum(0.0, z),
    "none": lambda z: z,
}
SCALES = (0.5, 1.0, 2.0, 4.0, 8.0)
RIDGES = (1e-8, 1e-6, 1e-4, 1e-2, 1.0)
WIDTHS = (50, 200, 800)
SEEDS = range(5)


def task_surface(rng, n):
    x = rng.uniform(-1, 1, (n, 2))
    y = np.sin(3 * x[:, 0]) * np.cos(2 * x[:, 1]) + 0.5 * x[:, 0] * x[:, 1] + rng.normal(0, 0.05, n)
    return x, y, "r2"


def task_spirals(rng, n):
    half = n // 2
    t = rng.uniform(0.25, 3.0, half) * math.pi
    arm = np.stack([t * np.cos(t), t * np.sin(t)], axis=1) / (3 * math.pi)
    x = np.concatenate([arm, -arm]) + rng.normal(0, 0.02, (2 * half, 2))
    y = np.concatenate([np.ones(half), -np.ones(half)])
    order = rng.permutation(2 * half)
    return x[order], y[order], "accuracy"


def task_mackey_glass(rng, n):
    """Predict a chaotic series 6 steps ahead from its last 8 values."""
    total, tau = n + 600, 17
    series = list(1.2 + 0.1 * rng.standard_normal(tau + 1))
    for _ in range(total):
        delayed = series[-tau - 1]
        series.append(series[-1] + 0.2 * delayed / (1 + delayed ** 10) - 0.1 * series[-1])
    s = np.array(series[300:])
    s = (s - s.mean()) / s.std()
    rows = np.stack([s[i:i + 8] for i in range(n)])
    return rows, s[8 + 5: 8 + 5 + n], "r2_in_time_order"


TASKS = {"surface (regression)": task_surface, "two spirals (classification)": task_spirals,
         "Mackey-Glass 6 steps ahead (time series)": task_mackey_glass}


def score(prediction, y, kind):
    if kind == "accuracy":
        return float(np.mean(np.sign(prediction) == y))
    return float(1 - np.sum((prediction - y) ** 2) / np.sum((y - y.mean()) ** 2))


def features(x, wave, width, scale, rng):
    w = rng.normal(0, scale, (x.shape[1], width))
    b = rng.uniform(0, 2 * math.pi, width)
    return lambda data: np.concatenate([WAVES[wave](data @ w + b), np.ones((len(data), 1))], axis=1)


def fit_readout(phi, y, ridge):
    gram = phi.T @ phi + ridge * len(phi) * np.eye(phi.shape[1])
    return np.linalg.solve(gram, phi.T @ y)


def run_one(task, wave, width, seed):
    rng = np.random.default_rng(seed)
    x, y, kind = TASKS[task](rng, 3000)
    if kind == "r2_in_time_order":                 # rows are already in time order: train on the past, test on the future
        kind = "r2"
    parts = (slice(0, 1500), slice(1500, 2200), slice(2200, 3000))
    train, valid, test = parts
    best = None
    for scale in SCALES:
        make = features(x, wave, width, scale, np.random.default_rng(1000 + seed))
        phi_train, phi_valid = make(x[train]), make(x[valid])
        for ridge in RIDGES:
            weights = fit_readout(phi_train, y[train], ridge)
            value = score(phi_valid @ weights, y[valid], kind)
            if best is None or value > best[0]:
                best = (value, scale, ridge, make, weights)
    _value, scale, ridge, make, weights = best
    return score(make(x[test]) @ weights, y[test], kind), scale, ridge


def main():
    results = {}
    for task in TASKS:
        print(f"\n{task}\n| waveform | " + " | ".join(f"{w} features" for w in WIDTHS) + " |\n|---|" + "---|" * len(WIDTHS))
        for wave in WAVES:
            cells = []
            for width in WIDTHS:
                scores = [run_one(task, wave, width, seed)[0] for seed in SEEDS]
                results[f"{task}|{wave}|{width}"] = scores
                cells.append(f"{np.mean(scores):.3f} ± {np.std(scores):.3f}")
            print(f"| {wave} | " + " | ".join(cells) + " |", flush=True)
    Path(__file__).with_name("wave_vs_spike_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
