"""A very small universal machine, so that "all programs" is something you can enumerate.

The language is Boolfuck: Brainfuck on a tape of bits. It is Turing-complete.

    +   flip the current bit           .   output the current bit
    >   move right                     <   move left
    [   skip to the matching ] if the current bit is 0
    ]   jump back to the matching [ if the current bit is 1

A program runs on an all-zero tape. When it reaches its end it starts again
from the top with the tape as it was left, so a short program can write an
endless sequence. A run stops when it has produced the bits asked for or used
up its step budget.

A program of n instructions costs n * log2(6) + n + 1 bits: n + 1 bits to say
how long it is, then log2(6) bits per instruction. Those costs make the prior
weights of all programs sum to 1.
"""

from __future__ import annotations

import itertools
import math

OPS = "+.><[]"
BITS_PER_OP = math.log2(len(OPS))


def program_bits(program: str) -> float:
    """Description length of a program under the prior used here."""
    return len(program) * BITS_PER_OP + len(program) + 1


def well_formed(program: str) -> bool:
    depth = 0
    for op in program:
        if op == "[":
            depth += 1
        elif op == "]":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _jumps(program: str) -> dict[int, int]:
    stack, table = [], {}
    for i, op in enumerate(program):
        if op == "[":
            stack.append(i)
        elif op == "]":
            j = stack.pop()
            table[i], table[j] = j, i
    return table


def run(program: str, want: int, max_steps: int) -> tuple[list[int], int]:
    """Run ``program`` until it has output ``want`` bits or used ``max_steps``. Returns (output, steps)."""
    if not program or not well_formed(program):
        return [], 0
    jumps = _jumps(program)
    tape: dict[int, int] = {}
    head = pc = steps = 0
    out: list[int] = []
    size = len(program)
    while steps < max_steps and len(out) < want:
        op = program[pc]
        steps += 1
        if op == "+":
            tape[head] = 1 - tape.get(head, 0)
        elif op == ".":
            out.append(tape.get(head, 0))
        elif op == ">":
            head += 1
        elif op == "<":
            head -= 1
        elif op == "[":
            if not tape.get(head, 0):
                pc = jumps[pc]
        elif op == "]":
            if tape.get(head, 0):
                pc = jumps[pc]
        pc += 1
        if pc >= size:
            pc = 0
    return out, steps


def programs(max_length: int):
    """Every well-formed program that outputs something, shortest first, in a fixed order."""
    for n in range(1, max_length + 1):
        for ops in itertools.product(OPS, repeat=n):
            program = "".join(ops)
            if "." in program and well_formed(program):
                yield program
