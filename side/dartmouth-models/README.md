# dartmouth-models

One working model for each line of thought at the 1956 Dartmouth Summer Research Project on Artificial Intelligence, small enough to read in a sitting.

## Report

The proposal (McCarthy, Minsky, Rochester, Shannon, 1955) listed its topics: automatic computers, language, neuron nets, the size of a calculation, self-improvement, abstraction, randomness and creativity. The people who came brought four different answers to "how would a machine think", and each is still alive.

| answer | who | here | what it shows when run |
|---|---|---|---|
| Search with symbols | Newell, Simon, McCarthy, More, Shannon | `GPS`, `lisp`, `prove`, `shannon_models.minimax` | Means-ends analysis solves the monkey-and-bananas problem in four steps by working backward from what is missing. The prover agrees with truth tables on 400 random formulas and prints its proofs. |
| Learn from experience | Samuel, Minsky | `SelfPlayLearner`, `MazeReinforcer` | After 30,000 games against itself the tic-tac-toe learner lost 0 of 2,000 games against a random player (962 wins, 38 draws moving first; 770 wins, 230 draws moving second). Untrained it lost 97 of 1,000. |
| Many simple parts in parallel | Selfridge, Rochester, McCulloch | `Pandemonium`, `HebbianMemory`, `threshold_unit`, `Perceptron` | Pandemonium reads 5×5 letters with two pixels flipped at over 90%. One layer of threshold units learns AND and OR and can never learn XOR. Three units wired by hand compute XOR. |
| Predict by compression | Solomonoff | `solomonoff-models` (next folder) | See that report. |
| Adapt blindly | Ashby (visitor) | `Homeostat` | Ten of ten machines reached stability by re-rolling their wiring at random whenever a value left its safe range, after between 0 and 23 re-rolls, and did so again after a connection was reversed. |

**What they tell us together, in the synthesis frame.** Each camp found a way to avoid enumerating everything:

- Search avoids it with a difference to reduce (GPS) or an evaluation function and a depth limit (minimax).
- Learning avoids it by storing what was already worked out (Samuel's rote memory holds 4,355 positions here).
- Parallel detectors avoid it by doing all the cheap tests at once and adding up the votes.
- Compression avoids it by preferring short descriptions, and is the only one with a proof of how wrong it can be.
- The homeostat avoids it by not computing at all and letting instability do the selecting.

None of them makes an intractable problem tractable in general. Each works where the problem has a structure its trick fits, and each fails off that structure in a known way: GPS when goals undo each other, rote learning when positions do not repeat, one layer of detectors on XOR, compression when the short program is expensive to find, the homeostat when stable configurations are rare. The useful question for a new model is which of these five tricks it is using and where that trick is known to stop.

## Install

    pip install -e side/dartmouth-models     # standard library only

## Use

```python
from dartmouth_models import *

lisp("((label fact (lambda (n) (cond ((eq n 0) 1) (t (* n (fact (- n 1))))))) 10)")    # 3628800

ops = [Operator("walk to box", needs={"at door"}, adds={"at box"}, removes={"at door"}),
       Operator("push box under bananas", needs={"at box"}, adds={"box under bananas", "at bananas"}, removes={"at box"}),
       Operator("climb box", needs={"box under bananas", "at bananas"}, adds={"on box"}),
       Operator("grab bananas", needs={"on box"}, adds={"has bananas"})]
GPS(ops).solve(start={"at door"}, goals={"has bananas"})

prove("(p -> q) -> (~q -> ~p)").proof             # a readable proof
prove("p -> q").countermodel                      # {'p': True, 'q': False}

player = SelfPlayLearner().train(30000)
player.play_against_random(1000, as_player="X")      # {'win': ..., 'draw': ..., 'loss': ...}

reader = Pandemonium(grid_features(5, 5)).fit(grids, labels)
reader.predict(new_grids); reader.worth()            # which feature demons matter

Perceptron().fit(X, y).converged_
HebbianMemory().fit(patterns).recall(damaged_pattern)
Homeostat(seed=0).run()
genetic_search(fitness, length=40)
```

Tests: `python -m unittest discover -s tests`.

## What is here

| person | model | module |
|---|---|---|
| John McCarthy | Lisp evaluator (quote, cond, lambda, label, define; atom, eq, car, cdr, cons) | `mccarthy.py` |
| Allen Newell, Herbert Simon | Means-ends analysis | `newell_simon.py` |
| Trenchard More | Complete propositional prover that prints its proof or a countermodel (not a reconstruction of his program) | `more.py` |
| Arthur Samuel | Self-play with rote memory and backed-up values | `samuel.py` |
| Oliver Selfridge | Pandemonium | `selfridge.py` |
| Warren McCulloch | Threshold-logic unit | `neurons.py` |
| Marvin Minsky | Reinforcement in a maze (the idea of SNARC); the XOR limit of one layer | `neurons.py` |
| Nathaniel Rochester | Hebbian memory | `neurons.py` |
| W. Ross Ashby | Homeostat | `ashby.py` |
| John Holland | Genetic search (invited, did not attend; the method is from 1975) | `holland.py` |
| Claude Shannon | see `shannon-models` | |
| Ray Solomonoff | see `solomonoff-models` | |

## What is not here

The Logic Theorist itself, Samuel's checkers and his learned evaluation polynomial, Trenchard More's own natural-deduction system, Alex Bernstein's chess program, Julian Bigelow's contributions. The perceptron learning rule is Rosenblatt's, who was not at Dartmouth; it is here for the limit Minsky and Papert proved. `HebbianMemory` is the standard later formulation of Hebb's rule, simpler than the 1956 IBM simulation. The earlier Dartmouth note in this account is `research/dartmouth-1955-1956.md` in the Eurorack-Onwards repository. It lists seven figures and marks the Shannon entropy demo, Rochester Hebbian net, More prover and McCarthy Lisp as not written; all four are written here.
