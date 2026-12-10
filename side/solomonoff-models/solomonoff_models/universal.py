"""Solomonoff induction with the infinities cut off, and Levin search.

``UniversalMixture`` is the universal prior restricted to programs of at most
``max_length`` instructions, each run for at most ``max_steps`` steps:

    M(x) = sum of 2^(-bits(p)) over programs p whose output begins with x

Prediction is M(x followed by 1) / M(x). Every program that fits the data
votes, and shorter programs vote louder. Nothing here is approximate except
the two cut-offs. The cut-offs are the whole difficulty: the real thing has
neither, and cannot be computed.

``LevinSearch`` finds a program that prints a given sequence. It tries
programs in an order that balances length against running time: in phase i,
a program of b bits gets 2^(i - b) steps. If a program of b bits prints the
target in t steps, the search finds it after about 2^b * t steps in total,
which is within a constant factor of the best any fixed search order can do
(Levin 1973). Solomonoff built his later learning systems on it.
"""

from __future__ import annotations

import math

from .base import SequenceModel, to_bits
from .machine import program_bits, programs, run


class UniversalMixture(SequenceModel):
    def __init__(self, max_length: int = 6, max_steps: int = 300, horizon: int = 48):
        """``horizon`` is the longest sequence the model can be asked about."""
        self.max_length = max_length
        self.max_steps = max_steps
        self.horizon = horizon
        # programs that write the same thing are one entry: (total weight, shortest program, output, count)
        merged: dict[tuple, list] = {}
        self.programs = 0
        for program in programs(max_length):                  # shortest first, so the first seen is a shortest
            output, _steps = run(program, horizon, max_steps)
            if not output:
                continue
            self.programs += 1
            entry = merged.get(tuple(output))
            if entry is None:
                merged[tuple(output)] = [2.0 ** -program_bits(program), program, output, 1]
            else:
                entry[0] += 2.0 ** -program_bits(program)
                entry[3] += 1
        self.table = [tuple(entry) for entry in merged.values()]
        self.reset()

    def reset(self) -> None:
        self.history: list[int] = []
        self.alive = list(range(len(self.table)))

    def update(self, bit: int) -> None:
        position = len(self.history)
        if position >= self.horizon:
            raise ValueError(f"this model was built with horizon={self.horizon}")
        self.history.append(int(bit))
        table = self.table
        self.alive = [i for i in self.alive if len(table[i][2]) > position and table[i][2][position] == bit]

    def mass(self) -> float:
        """M(x): total prior weight of programs still consistent with what has been read."""
        return sum(self.table[i][0] for i in self.alive)

    def p_one(self) -> float:
        position = len(self.history)
        ones = zeros = 0.0
        for i in self.alive:
            weight, _program, output, _count = self.table[i]
            if len(output) > position:
                if output[position]:
                    ones += weight
                else:
                    zeros += weight
        if ones + zeros == 0.0:
            return 0.5          # no program in the table explains the data: say so by not guessing
        return ones / (ones + zeros)

    def explanations(self, top: int = 5) -> list[dict]:
        """The leading explanations of the data: each is one distinct continuation, named by a shortest
        program that writes it, with the number of programs that agree and their share of the belief."""
        total = self.mass()
        rows = sorted((self.table[i] for i in self.alive), key=lambda r: (-r[0], r[1]))
        return [{"program": p, "bits": round(program_bits(p), 2), "programs_agreeing": count, "share": w / total}
                for w, p, _out, count in rows[:top]]

    def complexity(self) -> float:
        """-log2 M(x): an upper bound on the description length of the data in this language."""
        total = self.mass()
        return math.inf if total == 0.0 else -math.log2(total)


class LevinSearch:
    def __init__(self, max_length: int = 8, max_phase: int = 40):
        self.max_length = max_length
        self.max_phase = max_phase

    def search(self, target) -> dict | None:
        """Find a program whose output begins with ``target``. None if no phase up to the limit finds one."""
        want = to_bits(target)
        candidates = [(program_bits(p), p) for p in programs(self.max_length)]
        spent = 0
        for phase in range(1, self.max_phase + 1):
            for bits, program in candidates:
                budget = int(2.0 ** (phase - bits))
                if budget < 1:
                    continue
                output, steps = run(program, len(want), budget)
                spent += steps
                if output == want:
                    return {"program": program, "bits": round(bits, 2), "steps": steps, "phase": phase,
                            "total_steps": spent, "kt": round(bits + math.log2(max(steps, 1)), 2)}
        return None
