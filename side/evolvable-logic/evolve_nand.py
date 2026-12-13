"""An inductive loop steering a deductive circuit: evolve NAND gates into a 2-bit adder.

The circuit is a row of NAND gates. Each gate reads two earlier signals (an input or an earlier
gate), so signals only flow forward. Three signals are picked as the outputs. The target is 2-bit
addition: inputs a1 a0 b1 b0, outputs the three bits of a + b.

"Deductive" part: a circuit is checked on all 16 input rows, so a circuit that scores 48 of 48 is
proved correct, not sampled. "Inductive" part: a search loop proposes circuits and keeps what
scores at least as well. Two loops get the same number of circuit evaluations:

  random search   a brand-new random circuit every time
  evolution       keep one parent; make 4 mutated children; a child that scores at least as well
                  replaces the parent (the "1 + 4" strategy of cartesian genetic programming,
                  Miller and Thomson 2000)

Run over many seeds, because one lucky run proves nothing.

    python3 side/evolvable-logic/evolve_nand.py            # standard library only, about 2 minutes
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path

INPUTS = 4                     # a1, a0, b1, b0
ROWS = 1 << INPUTS             # 16 input combinations
MASK = (1 << ROWS) - 1
OUTPUTS = 3
GATES = 30
BUDGET = 200_000               # circuit evaluations per run
SEEDS = range(30)
MUTATION = 0.05                # chance that each gene changes in a child
CHILDREN = 4
HAND_DESIGN_GATES = 14         # a half adder (5 NANDs) plus a full adder (9 NANDs)
OUT = Path(__file__).with_name("evolve_nand_results.json")


def input_columns() -> list[int]:
    """Each input as a 16-bit number: bit r is the input's value on row r."""
    return [sum(((row >> (INPUTS - 1 - i)) & 1) << row for row in range(ROWS)) for i in range(INPUTS)]


def target_columns() -> list[int]:
    """The three sum bits (highest first) as 16-bit columns."""
    columns = [0] * OUTPUTS
    for row in range(ROWS):
        a, b = row >> 2, row & 3                   # the row number is a1 a0 b1 b0 read as binary
        total = a + b
        for k in range(OUTPUTS):
            columns[k] |= ((total >> (OUTPUTS - 1 - k)) & 1) << row
    return columns


BASE, TARGET = input_columns(), target_columns()


def random_circuit(rng) -> list[int]:
    """Genes: two source indices per gate, then the three output indices."""
    genes = []
    for g in range(GATES):
        genes += [rng.randrange(INPUTS + g), rng.randrange(INPUTS + g)]
    return genes + [rng.randrange(INPUTS + GATES) for _ in range(OUTPUTS)]


def signals(genes) -> list[int]:
    values = list(BASE)
    for g in range(GATES):
        values.append(~(values[genes[2 * g]] & values[genes[2 * g + 1]]) & MASK)      # NAND on all 16 rows at once
    return values


def score(genes) -> int:
    """Truth-table bits that are right, out of 48."""
    values = signals(genes)
    wrong = 0
    for k in range(OUTPUTS):
        wrong += bin(values[genes[2 * GATES + k]] ^ TARGET[k]).count("1")
    return ROWS * OUTPUTS - wrong


def mutate(genes, rng) -> list[int]:
    child = list(genes)
    for i in range(len(child)):
        if rng.random() < MUTATION:
            if i < 2 * GATES:
                child[i] = rng.randrange(INPUTS + i // 2)
            else:
                child[i] = rng.randrange(INPUTS + GATES)
    return child


def gates_used(genes) -> int:
    """Gates the outputs actually depend on."""
    needed, stack = set(), [genes[2 * GATES + k] for k in range(OUTPUTS)]
    while stack:
        s = stack.pop()
        if s >= INPUTS and s not in needed:
            needed.add(s)
            g = s - INPUTS
            stack += [genes[2 * g], genes[2 * g + 1]]
    return len(needed)


def check_by_plain_arithmetic(genes) -> bool:
    """Independent check: run the circuit one row at a time with ordinary true/false and compare with a + b."""
    for a in range(4):
        for b in range(4):
            wires = [bool(a & 2), bool(a & 1), bool(b & 2), bool(b & 1)]
            for g in range(GATES):
                wires.append(not (wires[genes[2 * g]] and wires[genes[2 * g + 1]]))
            got = sum(int(wires[genes[2 * GATES + k]]) << (OUTPUTS - 1 - k) for k in range(OUTPUTS))
            if got != a + b:
                return False
    return True


def run_random(seed):
    rng = random.Random(seed)
    best, best_genes = -1, None
    for used in range(1, BUDGET + 1):
        genes = random_circuit(rng)
        s = score(genes)
        if s > best:
            best, best_genes = s, genes
            if s == ROWS * OUTPUTS:
                return best, used, best_genes
    return best, BUDGET, best_genes


def run_evolution(seed):
    rng = random.Random(seed)
    parent = random_circuit(rng)
    best, used = score(parent), 1
    while used < BUDGET and best < ROWS * OUTPUTS:
        for _ in range(CHILDREN):
            child = mutate(parent, rng)
            s = score(child)
            used += 1
            if s >= best:                          # ties accepted: sideways moves let the search drift
                parent, best = child, s
            if best == ROWS * OUTPUTS or used >= BUDGET:
                break
    return best, used, parent


def main():
    started = time.time()
    report = {"settings": {"gates": GATES, "budget": BUDGET, "seeds": len(SEEDS), "mutation": MUTATION,
                           "children": CHILDREN}}
    print(f"target: 2-bit addition, {ROWS * OUTPUTS} truth-table bits; {GATES} NAND gates; "
          f"{BUDGET:,} evaluations per run; {len(SEEDS)} seeds\n")
    print("| search | runs that found a fully correct adder | median evaluations when solved | best score in unsolved runs | gates used by solutions (min-median-max) |")
    print("|---|---|---|---|---|")
    for name, run in (("random search", run_random), ("evolution (1 + 4)", run_evolution)):
        solved, evaluations, unsolved_best, sizes = 0, [], [], []
        for seed in SEEDS:
            best, used, genes = run(seed)
            if best == ROWS * OUTPUTS:
                assert check_by_plain_arithmetic(genes), "a circuit scored 48 of 48 but fails ordinary addition"
                solved += 1; evaluations.append(used); sizes.append(gates_used(genes))
            else:
                unsolved_best.append(best)
        report[name] = {"solved": solved, "evaluations_when_solved": evaluations, "unsolved_best": unsolved_best,
                        "gates_used": sizes}
        median = f"{int(statistics.median(evaluations)):,}" if evaluations else "-"
        worst = f"{min(unsolved_best)}-{max(unsolved_best)} of 48" if unsolved_best else "-"
        size = f"{min(sizes)}-{int(statistics.median(sizes))}-{max(sizes)}" if sizes else "-"
        print(f"| {name} | {solved} of {len(SEEDS)} | {median} | {worst} | {size} |", flush=True)
    report["hand_design_gates"] = HAND_DESIGN_GATES
    report["seconds"] = round(time.time() - started, 1)
    OUT.write_text(json.dumps(report, indent=1))
    print(f"\nA textbook hand design uses {HAND_DESIGN_GATES} NAND gates. Done in {report['seconds']} s.")


if __name__ == "__main__":
    main()
