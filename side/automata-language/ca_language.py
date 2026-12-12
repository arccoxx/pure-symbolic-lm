"""Cellular automata as a language model: every Wolfram rule, and a neural cellular automaton.

Task: predict the next character of dictionary text from the previous 8
characters. Score: bits per character on held-out text (lower is better) and
top-1 accuracy. Text and splits are the ones pslm.bench.lm_v1 already uses.

Models, all seeing the same 8 characters:

  n-gram            character counts with back-off, orders 1 to 9 (the non-neural reference)
  linear            a linear readout on the raw input bits (what you get with no automaton at all)
  CA reservoir      the input bits are written onto a ring of cells, an elementary cellular automaton
                    (one of Wolfram's 256 rules) runs for a few steps, and a linear readout is fitted on
                    every cell at every step (Yilmaz 2014). Nothing in the automaton is trained.
  random ReLU       the same number of features from random projections, as a control
  MLP               an ordinary trained network on the same input
  neural CA         one small update rule, learned, applied to every cell for 8 steps (weights shared
                    across cells and steps), then read out from the last cell
  conv net          the neural CA without the sharing across steps (8 separate layers), as a control

Sweep: all 256 rules are ranked by a closed-form ridge readout on a dev split. The best rules, the
famous ones (30, 90, 110, 150) and the worst then get a properly trained probability readout and are
scored on the test split, which plays no part in any choice.

    python3 side/automata-language/ca_language.py            # about 40 minutes on two cores; needs numpy and PyTorch
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ALPHABET = "abcdefghijklmnopqrstuvwxyz #"          # '#' stands for anything else
INDEX = {c: i for i, c in enumerate(ALPHABET)}
BITS = 5
CONTEXT = 8
COPIES = 4                                          # the input is written onto the ring this many times, shuffled
STEPS = 4
N_TRAIN, N_SWEEP, N_DEV, N_TEST = 600_000, 150_000, 50_000, 100_000
FAMOUS = (30, 90, 110, 150)
OUT = Path(__file__).with_name("ca_language_results.json")


def encode(sentences, limit):
    out = []
    for words in sentences:
        for ch in " ".join(words) + " ":
            out.append(INDEX.get(ch, INDEX["#"]))
        if len(out) >= limit + CONTEXT:
            break
    return np.array(out[: limit + CONTEXT], dtype=np.int64)


def windows(stream):
    """Rows of CONTEXT previous characters, and the character that followed."""
    x = np.stack([stream[i: len(stream) - CONTEXT + i] for i in range(CONTEXT)], axis=1)
    return x, stream[CONTEXT:]


def to_bits(x):
    """[n, CONTEXT] characters -> [n, CONTEXT * BITS] bits."""
    return ((x[:, :, None] >> np.arange(BITS)) & 1).reshape(len(x), -1).astype(np.uint8)


def ring_layout(seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(CONTEXT * BITS) for _ in range(COPIES)])


def ca_features(bits, rule, steps, layout):
    """Run elementary rule ``rule`` on a ring; return every cell at every step, including the start."""
    table = np.array([(rule >> k) & 1 for k in range(8)], dtype=np.uint8)
    state = bits[:, layout]
    frames = [state]
    for _ in range(steps):
        state = table[(np.roll(state, 1, axis=1) << 2) | (state << 1) | np.roll(state, -1, axis=1)]
        frames.append(state)
    return np.concatenate(frames, axis=1)


def ridge_accuracy(f_train, y_train, f_dev, y_dev, ridge=1e-3):
    a = np.concatenate([f_train.astype(np.float32), np.ones((len(f_train), 1), np.float32)], axis=1)
    b = np.concatenate([f_dev.astype(np.float32), np.ones((len(f_dev), 1), np.float32)], axis=1)
    gram = a.T @ a + ridge * len(a) * np.eye(a.shape[1], dtype=np.float32)
    target = np.zeros((len(a), len(ALPHABET)), np.float32)
    target[np.arange(len(a)), y_train] = 1.0
    weights = np.linalg.solve(gram.astype(np.float64), (a.T @ target).astype(np.float64))
    return float(np.mean((b @ weights).argmax(axis=1) == y_dev))


def train_net(net, make_input, x_train, y_train, epochs, lr=2e-3, batch=1024, seed=0):
    torch.manual_seed(seed)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(y_train)
    total = epochs * (n // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=total)
    y_all = torch.from_numpy(y_train)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(n, generator=generator)
        for i in range(n // batch):
            idx = order[i * batch:(i + 1) * batch]
            loss = torch.nn.functional.cross_entropy(net(make_input(x_train[idx.numpy()])), y_all[idx])
            optimiser.zero_grad(); loss.backward(); optimiser.step(); schedule.step()
    return net


def evaluate(net, make_input, x, y):
    """(bits per character, accuracy)"""
    bits = hits = 0.0
    with torch.no_grad():
        for i in range(0, len(y), 8192):
            logits = net(make_input(x[i:i + 8192]))
            target = torch.from_numpy(y[i:i + 8192])
            bits += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum")) / math.log(2)
            hits += float((logits.argmax(dim=1) == target).sum())
    return bits / len(y), hits / len(y)


def readout_score(f_train, y_train, f_test, y_test, epochs=6):
    as_float = lambda f: torch.from_numpy(f.astype(np.float32))
    net = train_net(torch.nn.Linear(f_train.shape[1], len(ALPHABET)), as_float, f_train, y_train, epochs)
    return evaluate(net, as_float, f_test, y_test)


class NGram:
    """Character n-gram with Witten-Bell back-off."""

    def __init__(self, order):
        self.order = order
        self.counts = [defaultdict(lambda: defaultdict(int)) for _ in range(order)]

    def fit(self, stream):
        s = stream.tolist()
        for k in range(self.order):
            table = self.counts[k]
            for t in range(k, len(s)):
                table[tuple(s[t - k:t])][s[t]] += 1
        return self

    def prob(self, history, symbol):
        p = 1.0 / len(ALPHABET)
        for k in range(min(self.order, len(history) + 1)):
            seen = self.counts[k].get(tuple(history[len(history) - k:]))
            if not seen:
                break
            total, distinct = sum(seen.values()), len(seen)
            p = (seen.get(symbol, 0) + distinct * p) / (total + distinct)
        return p

    def score(self, x, y):
        bits = hits = 0.0
        for row, target in zip(x.tolist(), y.tolist()):
            probs = [self.prob(row, s) for s in range(len(ALPHABET))]
            bits -= math.log2(probs[target])
            hits += max(range(len(ALPHABET)), key=probs.__getitem__) == target
        return bits / len(y), hits / len(y)


class NeuralCA(torch.nn.Module):
    """One learned local rule, applied to every cell, ``steps`` times. ``shared=False`` gives each step its own rule."""

    def __init__(self, channels=64, steps=CONTEXT, shared=True):
        super().__init__()
        self.embed = torch.nn.Embedding(len(ALPHABET), channels)
        rule = lambda: torch.nn.Sequential(torch.nn.Conv1d(channels, 2 * channels, 3, padding=1), torch.nn.ReLU(),
                                           torch.nn.Conv1d(2 * channels, channels, 1))
        self.rules = torch.nn.ModuleList([rule()] if shared else [rule() for _ in range(steps)])
        self.steps, self.shared = steps, shared
        self.read = torch.nn.Linear(channels, len(ALPHABET))

    def forward(self, x):
        state = self.embed(x).transpose(1, 2)                  # [batch, channels, cells]
        for t in range(self.steps):
            state = state + self.rules[0 if self.shared else t](state)
        return self.read(state[:, :, -1])


def main():
    from pslm.bench.lm_v1 import gather
    from pslm.refs import References

    started = time.time()
    refs = References()
    train, held_examples, _held_definitions, _dropped, dev_examples = gather(refs)
    if refs.missing:
        raise SystemExit(f"missing reference files {refs.missing}; run scripts/fetch_refs.py first")
    x_train, y_train = windows(encode(train, N_TRAIN))
    x_dev, y_dev = windows(encode(dev_examples, N_DEV))
    x_test, y_test = windows(encode(held_examples, N_TEST))
    stream_train = encode(train, N_TRAIN)
    del train
    b_train, b_dev, b_test = to_bits(x_train), to_bits(x_dev), to_bits(x_test)
    layout = ring_layout()
    results = {"settings": {"context": CONTEXT, "copies": COPIES, "steps": STEPS, "train": len(y_train),
                            "dev": len(y_dev), "test": len(y_test), "alphabet": ALPHABET}, "test": {}}
    print(f"train {len(y_train)}  dev {len(y_dev)}  test {len(y_test)} characters", flush=True)

    def record(name, score):
        results["test"][name] = {"bits_per_char": round(score[0], 4), "accuracy": round(score[1], 4)}
        print(f"  {name:<46} {score[0]:.3f} bits/char   {score[1]:.3f} accuracy", flush=True)
        OUT.write_text(json.dumps(results, indent=1))

    print("reference: character n-grams", flush=True)
    for order in (1, 2, 3, 5, 9):
        record(f"n-gram, {order - 1} characters of history", NGram(order).fit(stream_train).score(x_test[:20000], y_test[:20000]))

    print("sweep of all 256 rules (ridge readout, dev accuracy)", flush=True)
    sweep = {}
    for rule in range(256):
        sweep[rule] = ridge_accuracy(ca_features(b_train[:N_SWEEP], rule, STEPS, layout), y_train[:N_SWEEP],
                                     ca_features(b_dev, rule, STEPS, layout), y_dev)
        if rule % 32 == 31:
            print(f"  rules 0-{rule} done, best so far {max(sweep.values()):.4f}", flush=True)
    ranked = sorted(sweep, key=lambda r: -sweep[r])
    results["sweep_dev_accuracy"] = {str(r): round(sweep[r], 4) for r in range(256)}
    results["sweep_ranked"] = ranked
    no_automaton = ridge_accuracy(b_train[:N_SWEEP][:, layout], y_train[:N_SWEEP], b_dev[:, layout], y_dev)
    results["sweep_no_automaton_dev_accuracy"] = round(no_automaton, 4)
    print(f"  best {ranked[:8]} -> {[round(sweep[r], 4) for r in ranked[:8]]}")
    print(f"  worst {ranked[-4:]} -> {[round(sweep[r], 4) for r in ranked[-4:]]};  no automaton: {no_automaton:.4f}", flush=True)

    print("test scores with a trained probability readout", flush=True)
    record("linear on raw bits (no automaton)", readout_score(b_train, y_train, b_test, y_test))
    chosen = list(dict.fromkeys(ranked[:5] + list(FAMOUS) + ranked[-1:]))
    for rule in chosen:
        tag = "best on dev" if rule == ranked[0] else "worst on dev" if rule == ranked[-1] else ""
        record(f"CA reservoir, rule {rule} {tag}".strip(),
               readout_score(ca_features(b_train, rule, STEPS, layout), y_train, ca_features(b_test, rule, STEPS, layout), y_test))
    best = ranked[0]
    for steps in (1, 2, 8, 16):
        record(f"CA reservoir, rule {best}, {steps} steps",
               readout_score(ca_features(b_train, best, steps, layout), y_train, ca_features(b_test, best, steps, layout), y_test))

    width = len(layout) * (STEPS + 1)
    rng = np.random.default_rng(1)
    projection = rng.normal(0, 1 / math.sqrt(CONTEXT * BITS), (CONTEXT * BITS, width)).astype(np.float32)
    offset = rng.normal(0, 0.5, width).astype(np.float32)
    relu = lambda b: np.maximum(0.0, (b.astype(np.float32) * 2 - 1) @ projection + offset)
    record(f"random ReLU features ({width}, untrained)", readout_score(relu(b_train), y_train, relu(b_test), y_test))

    one_hot = lambda x: torch.nn.functional.one_hot(torch.from_numpy(x), len(ALPHABET)).float().flatten(1)
    mlp = torch.nn.Sequential(torch.nn.Linear(CONTEXT * len(ALPHABET), 512), torch.nn.ReLU(), torch.nn.Linear(512, 512),
                              torch.nn.ReLU(), torch.nn.Linear(512, len(ALPHABET)))
    record("MLP, trained", evaluate(train_net(mlp, one_hot, x_train, y_train, 6), one_hot, x_test, y_test))
    ids = lambda x: torch.from_numpy(x)
    for shared in (True, False):
        net = NeuralCA(shared=shared)
        size = sum(p.numel() for p in net.parameters())
        name = f"neural CA, one shared rule ({size:,} weights)" if shared else f"conv net, 8 separate rules ({size:,} weights)"
        record(name, evaluate(train_net(net, ids, x_train, y_train, 6), ids, x_test, y_test))
    results["minutes"] = round((time.time() - started) / 60, 1)
    OUT.write_text(json.dumps(results, indent=1))
    print(f"done in {results['minutes']} minutes")


if __name__ == "__main__":
    main()
