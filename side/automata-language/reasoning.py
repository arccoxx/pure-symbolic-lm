"""Does it reason? Four step-by-step tasks, trained on short inputs and tested on longer ones.

A model that has only memorised patterns does well at the lengths it was trained on and falls apart
on longer inputs. A model that has learned the procedure keeps working. So every score below is
reported at the training length and at 2x and 4x that length, and the headline number is the share
of inputs answered entirely correctly (every cell right), not per-cell accuracy.

Tasks (each asks for one answer per cell):

  parity     bits in, running parity out: is the number of 1s so far odd?
  addition   two binary numbers, lowest digit first, one digit pair per cell; the sum's digits out.
             The carry has to travel.
  brackets   a string of ( and ); per cell: is everything so far properly closed?
             Needs counting.
  inference  a chain of cells, some linked to their neighbour and some not, and one cell marked
             "known true". Per cell: does it follow from the known one through an unbroken chain of
             links? This is repeated modus ponens, in both directions.

Models:

  neural CA        one learned local rule, applied to every cell, for 2 steps per cell of input
                   (so longer inputs get more steps, with the same rule)
  fused CA         the same, plus a track of bits that moves by a fixed Wolfram rule (60 or 110) which
                   the learned rule can read; and a control where the bit track is held still
  conv net         a separate learned rule for each of 32 steps (always 32 steps, however long the input)
  GRU              a standard recurrent network read in both directions, as the usual sequence model

Train on lengths 8 to 16, 1,500 steps, three seeds each. Test on 2,000 fresh inputs per length.

    python3 side/automata-language/reasoning.py            # about an hour on two cores; needs PyTorch
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

OUT = Path(__file__).with_name("reasoning_results.json")
TRAIN_MIN, TRAIN_MAX = 8, 16
TEST_LENGTHS = (16, 32, 64)
SEEDS = (0, 1, 2)
TRAIN_STEPS, BATCH, CHANNELS = 1500, 64, 32
SYMBOLS = 4                     # every task encodes a cell as one of at most 4 symbols


# ---- tasks: each returns (inputs [n, L] in 0..3, targets [n, L] in 0..1) -------------------------

def task_parity(n, length, g):
    x = torch.randint(0, 2, (n, length), generator=g)
    return x, x.cumsum(1) % 2


def task_addition(n, length, g):
    a = torch.randint(0, 2, (n, length), generator=g)
    b = torch.randint(0, 2, (n, length), generator=g)
    a[:, -1] = 0; b[:, -1] = 0                                   # leave room for the last carry
    carry = torch.zeros(n, dtype=torch.long)
    out = torch.zeros(n, length, dtype=torch.long)
    for i in range(length):
        total = a[:, i] + b[:, i] + carry
        out[:, i], carry = total % 2, total // 2
    return a * 2 + b, out


def task_brackets(n, length, g):
    x = torch.randint(0, 2, (n, length), generator=g)            # 0 = "(", 1 = ")"
    # bias toward nearly balanced strings, otherwise the answer is almost always "no"
    flip = torch.rand(n, length, generator=g) < 0.5
    alternating = (torch.arange(length) % 2).expand(n, length)
    x = torch.where(flip, alternating, x)
    depth = (1 - 2 * x).cumsum(1)
    broken = (depth < 0).cumsum(1) > 0
    return x, ((depth == 0) & ~broken).long()


def task_inference(n, length, g):
    link = (torch.rand(n, length, generator=g) < 0.8).long()     # link[i]: cell i is linked to cell i + 1
    source = torch.randint(0, length, (n,), generator=g)
    known = torch.zeros(n, length, dtype=torch.long)
    known[torch.arange(n), source] = 1
    reach = known.clone()
    for _ in range(length):                                      # spread truth along unbroken links
        right = torch.zeros_like(reach); right[:, 1:] = reach[:, :-1] * link[:, :-1]
        left = torch.zeros_like(reach); left[:, :-1] = reach[:, 1:] * link[:, :-1]
        reach = (reach + right + left).clamp(max=1)
    return link * 2 + known, reach


TASKS = {"parity": task_parity, "addition": task_addition, "brackets": task_brackets, "inference": task_inference}


# ---- models --------------------------------------------------------------------------------------

class CellularModel(torch.nn.Module):
    """rule=None: plain neural CA. rule=k: fused with Wolfram rule k on a two-bit-per-cell track.
    shared=False: a separate learned rule per step (a conv net of fixed depth)."""

    def __init__(self, rule=None, shared=True, fixed_steps=2 * TRAIN_MAX, channels=CHANNELS):
        super().__init__()
        self.rule, self.shared, self.fixed_steps = rule, shared, fixed_steps
        self.embed = torch.nn.Embedding(SYMBOLS, channels)
        extra = 2 if rule is not None else 0
        make = lambda: torch.nn.Sequential(torch.nn.Conv1d(channels + extra, 2 * channels, 3, padding=1), torch.nn.ReLU(),
                                           torch.nn.Conv1d(2 * channels, channels, 1))
        self.rules = torch.nn.ModuleList([make()] if shared else [make() for _ in range(fixed_steps)])
        self.norm = torch.nn.GroupNorm(1, channels)
        self.read = torch.nn.Conv1d(channels, 2, 1)
        if rule is not None:
            self.register_buffer("table", torch.tensor([(rule >> k) & 1 for k in range(8)], dtype=torch.long))

    def forward(self, x):
        n, length = x.shape
        state = self.embed(x).transpose(1, 2)
        bits = torch.stack([x >> 1, x & 1], dim=2).flatten(1) if self.rule is not None else None   # tape of 2L bits
        steps = 2 * length if self.shared else self.fixed_steps
        for t in range(steps):
            inputs = state
            if bits is not None:
                bits = self.table[(torch.roll(bits, 1, 1) << 2) | (bits << 1) | torch.roll(bits, -1, 1)]
                inputs = torch.cat([state, bits.view(n, length, 2).transpose(1, 2).float()], dim=1)
            state = self.norm(state + self.rules[0 if self.shared else t](inputs))
        return self.read(state)                                   # [n, 2, L]


class GRUModel(torch.nn.Module):
    def __init__(self, channels=CHANNELS):
        super().__init__()
        self.embed = torch.nn.Embedding(SYMBOLS, channels)
        self.gru = torch.nn.GRU(channels, channels, num_layers=2, batch_first=True, bidirectional=True)
        self.read = torch.nn.Linear(2 * channels, 2)

    def forward(self, x):
        out, _ = self.gru(self.embed(x))
        return self.read(out).transpose(1, 2)


MODELS = {
    "neural CA": lambda: CellularModel(),
    "fused, bits held still (rule 204)": lambda: CellularModel(rule=204),
    "fused with rule 60": lambda: CellularModel(rule=60),
    "fused with rule 110": lambda: CellularModel(rule=110),
    "conv net, 32 separate rules": lambda: CellularModel(shared=False),
    "GRU, both directions": lambda: GRUModel(),
}


def train(model, task, seed):
    g = torch.Generator().manual_seed(1000 + seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=2e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=TRAIN_STEPS)
    for _ in range(TRAIN_STEPS):
        length = int(torch.randint(TRAIN_MIN, TRAIN_MAX + 1, (1,), generator=g))
        x, y = TASKS[task](BATCH, length, g)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        optimiser.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step(); schedule.step()
    return model


def test(model, task, length, n=2000):
    g = torch.Generator().manual_seed(99_000 + length)            # the same test inputs for every model
    x, y = TASKS[task](n, length, g)
    with torch.no_grad():
        right = torch.cat([model(x[i:i + 250]).argmax(1) for i in range(0, n, 250)]) == y
    return float(right.all(dim=1).float().mean()), float(right.float().mean())


def main():
    started = time.time()
    results = {"settings": {"train_lengths": [TRAIN_MIN, TRAIN_MAX], "test_lengths": list(TEST_LENGTHS),
                            "seeds": list(SEEDS), "train_steps": TRAIN_STEPS, "channels": CHANNELS}, "tasks": {}}
    for task in TASKS:
        g = torch.Generator().manual_seed(5)
        _x, y = TASKS[task](4000, 32, g)
        guess = max(float(y.float().mean()), 1 - float(y.float().mean()))
        results["tasks"][task] = {"always_guess_the_commoner_answer_per_cell": round(guess, 3), "models": {}}
        print(f"\n{task}   (always guessing the commoner answer gets {guess:.3f} of cells, and almost no whole inputs)")
        print("| model | whole inputs right at 16 | at 32 | at 64 | cells right at 64 |\n|---|---|---|---|---|", flush=True)
        for name, make in MODELS.items():
            runs = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = train(make(), task, seed)
                runs.append([test(model, task, length) for length in TEST_LENGTHS])
            whole = [[run[i][0] for run in runs] for i in range(len(TEST_LENGTHS))]
            cells = [run[-1][1] for run in runs]
            results["tasks"][task]["models"][name] = {
                "whole_inputs_right": {str(length): [round(v, 4) for v in whole[i]] for i, length in enumerate(TEST_LENGTHS)},
                "cells_right_at_longest": [round(v, 4) for v in cells]}
            cell = lambda values: f"{statistics.fmean(values):.3f} ({min(values):.2f}-{max(values):.2f})"
            print(f"| {name} | " + " | ".join(cell(w) for w in whole) + f" | {statistics.fmean(cells):.3f} |", flush=True)
            OUT.write_text(json.dumps(results, indent=1))
    results["minutes"] = round((time.time() - started) / 60, 1)
    OUT.write_text(json.dumps(results, indent=1))
    print(f"\ndone in {results['minutes']} minutes")


if __name__ == "__main__":
    main()
