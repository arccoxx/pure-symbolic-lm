"""Follow-up to ca_language.py: a fused automaton, and a fairer n-gram reference.

1. Fused model. Each of the 8 cells carries learned channels AND five bits. At every step the bits
   move by a fixed Wolfram rule along the 40-bit tape, and the learned rule reads its own channels
   together with its neighbours' channels and bits. So a frozen cellular automaton and a learned
   neural cellular automaton run side by side and the learned one can use what the frozen one makes.
   Compared, over two seeds each and with shorter training than the first run, with: the same model with the bits held still (rule 204, the
   identity, so the bits are just a second copy of the input), and the plain neural CA.
2. A two-sided variant: the learned rule is applied with the tape read left-to-right and
   right-to-left and the two results are added ("integrate from both sides").
3. N-gram reference with a caution setting chosen on the dev split, because plain Witten-Bell
   back-off got worse with long histories in the first run.

    python3 side/automata-language/hybrid.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ca_language as base  # noqa: E402

OUT = Path(__file__).with_name("hybrid_results.json")
SEEDS = (0, 1)
EPOCHS = 2            # the first run used 6; each training takes about 4 minutes per epoch on two cores


class FusedCA(torch.nn.Module):
    def __init__(self, rule: int | None, channels=64, steps=base.CONTEXT, two_sided=False):
        super().__init__()
        self.rule, self.steps, self.two_sided = rule, steps, two_sided
        self.embed = torch.nn.Embedding(len(base.ALPHABET), channels)
        extra = base.BITS if rule is not None else 0
        make = lambda: torch.nn.Sequential(torch.nn.Conv1d(channels + extra, 2 * channels, 3, padding=1), torch.nn.ReLU(),
                                           torch.nn.Conv1d(2 * channels, channels, 1))
        self.update = make()
        self.update_back = make() if two_sided else None
        self.read = torch.nn.Linear(channels, len(base.ALPHABET))
        if rule is not None:
            self.register_buffer("table", torch.tensor([(rule >> k) & 1 for k in range(8)], dtype=torch.long))
            self.register_buffer("shifts", torch.arange(base.BITS))

    def forward(self, x):
        state = self.embed(x).transpose(1, 2)                                   # [batch, channels, 8]
        bits = None
        if self.rule is not None:
            bits = ((x[:, :, None] >> self.shifts) & 1).flatten(1)              # [batch, 40], one ring
        for _ in range(self.steps):
            if bits is not None:
                bits = self.table[(torch.roll(bits, 1, 1) << 2) | (bits << 1) | torch.roll(bits, -1, 1)]
                seen = bits.view(len(x), base.CONTEXT, base.BITS).transpose(1, 2).float()
                inputs = torch.cat([state, seen], dim=1)
            else:
                inputs = state
            change = self.update(inputs)
            if self.two_sided:
                change = change + self.update_back(inputs.flip(2)).flip(2)
            state = state + change
        return self.read(state[:, :, -1])


class CautiousNGram(base.NGram):
    def __init__(self, order, caution):
        super().__init__(order)
        self.caution = caution

    def prob(self, history, symbol):
        p = 1.0 / len(base.ALPHABET)
        for k in range(min(self.order, len(history) + 1)):
            seen = self.counts[k].get(tuple(history[len(history) - k:]))
            if not seen:
                break
            weight = len(seen) * (self.caution if k else 1.0)
            p = (seen.get(symbol, 0) + weight * p) / (sum(seen.values()) + weight)
        return p


def main():
    from pslm.bench.lm_v1 import gather
    from pslm.refs import References

    started = time.time()
    refs = References()
    train, held_examples, _d, _dropped, dev_examples = gather(refs)
    stream_train = base.encode(train, base.N_TRAIN)
    x_train, y_train = base.windows(stream_train)
    x_dev, y_dev = base.windows(base.encode(dev_examples, base.N_DEV))
    x_test, y_test = base.windows(base.encode(held_examples, base.N_TEST))
    del train
    results = {"ngram_dev": {}, "test": {}}

    print("n-gram with caution, chosen on dev (5,000 dev characters)", flush=True)
    best = None
    for order in (5, 6, 7, 9):
        fitted = CautiousNGram(order, 1.0).fit(stream_train)
        for caution in (1.0, 2.0, 4.0, 8.0, 16.0):
            fitted.caution = caution
            bits, _ = fitted.score(x_dev[:5000], y_dev[:5000])
            results["ngram_dev"][f"{order - 1}/{caution:g}"] = round(bits, 4)
            if best is None or bits < best[0]:
                best = (bits, order, caution)
        if order == best[1]:
            keep = fitted
    keep.caution = best[2]
    score = keep.score(x_test[:20000], y_test[:20000])
    name = f"n-gram, {best[1] - 1} characters of history, caution {best[2]:g}"
    results["test"][name] = {"bits_per_char": round(score[0], 4), "accuracy": round(score[1], 4)}
    print(f"  {name}: {score[0]:.3f} bits/char, {score[1]:.3f} accuracy", flush=True)
    del keep, fitted

    ids = lambda x: torch.from_numpy(x)
    variants = [("neural CA alone", dict(rule=None)),
                ("fused, bits held still (rule 204)", dict(rule=204)),
                ("fused with rule 60", dict(rule=60)),
                ("fused with rule 110", dict(rule=110)),
                ("neural CA alone, two-sided", dict(rule=None, two_sided=True))]
    for name, settings in variants:
        scores = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = FusedCA(**settings)
            base.train_net(net, ids, x_train, y_train, EPOCHS, seed=seed)
            scores.append(base.evaluate(net, ids, x_test, y_test))
        bits = [s[0] for s in scores]
        results["test"][name] = {"bits_per_char": [round(b, 4) for b in bits], "mean": round(statistics.fmean(bits), 4),
                                 "spread": round(max(bits) - min(bits), 4),
                                 "accuracy": round(statistics.fmean(s[1] for s in scores), 4),
                                 "weights": sum(p.numel() for p in net.parameters())}
        print(f"  {name:<36} {statistics.fmean(bits):.3f} bits/char (seeds {', '.join(f'{b:.3f}' for b in bits)})", flush=True)
        OUT.write_text(json.dumps(results, indent=1))
    results["minutes"] = round((time.time() - started) / 60, 1)
    OUT.write_text(json.dumps(results, indent=1))
    print(f"done in {results['minutes']} minutes")


if __name__ == "__main__":
    main()
