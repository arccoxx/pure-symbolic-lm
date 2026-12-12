# Cellular automata for language, and whether they reason

Three experiments on one question: is a cellular automaton, a neural cellular automaton, or the two fused together a good base for a language computer?

**Short answer.** A learned neural cellular automaton is a real, compact model: with 36,572 weights it matches a network eleven times its size on next-character prediction. A fixed Wolfram rule adds nothing to it. Neither beats plain character counts on text. On reasoning tests, the automata learned every task at the lengths they were trained on and broke on longer inputs, while an ordinary recurrent network kept working. So in these tests the automaton models mostly learned patterns of a certain size, not the procedure.

A neural cellular automaton is a small neural network. Nothing here belongs in the no-neural-network core of `pslm`; it is a labelled hybrid in `side/`.

## 1. Next character of dictionary text (`ca_language.py`)

Predict the next character from the previous 8. 600,000 training characters, 100,000 test characters, the same splits `pslm.bench.lm_v1` uses. Bits per character, lower is better.

| model | bits per character | top-1 accuracy |
|---|---:|---:|
| character counts, 8 characters of history, caution chosen on dev | **2.478** | 0.483 |
| conv net, 8 separate learned rules (267,292 weights) | 2.551 | 0.469 |
| MLP, trained (392,220 weights) | 2.686 | 0.450 |
| neural CA, one shared learned rule (36,572 weights) | 2.688 | 0.441 |
| character counts, 4 characters of history, plain back-off | 2.726 | 0.461 |
| CA reservoir, best rule (153), 16 steps | 3.427 | 0.320 |
| CA reservoir, best rule (153), 4 steps | 3.471 | 0.295 |
| random ReLU features, untrained, same size | 3.494 | 0.289 |
| character counts, 1 character of history | 3.527 | 0.254 |
| CA reservoir, rule 110 | 3.554 | 0.282 |
| CA reservoir, rule 30 | 3.560 | 0.282 |
| linear readout, no automaton | 3.762 | 0.241 |
| CA reservoir, worst rule (240) | 3.767 | 0.242 |

A "CA reservoir" writes the input bits on a ring, runs one of Wolfram's 256 rules without training anything, and fits a linear readout on the cells.

- **All 256 rules were tried.** The best four are 153, 195, 60 and 102, which are the same rule up to mirror image and inversion: each cell becomes the XOR of itself and one neighbour. XOR helps because it makes combinations of input bits that a linear readout cannot make for itself.
- **Rule 110 ranks 82nd of 256 and rule 30 ranks 121st.** Being a universal computer, or looking random, does not make a rule a good feature maker.
- **The best untrained automaton is about as good as knowing one previous character**, and no better than random ReLU features of the same size. More steps help a little (3.47 to 3.43 from 4 to 16 steps).
- **The learned neural CA is efficient**: equal to the MLP with a small fraction of the weights. Letting each step have its own rule (the conv net) is better still, so sharing one rule across steps costs accuracy here.
- **Plain counts win.** The count table needed its caution setting tuned on dev, and dev preferred the largest value offered (16), so its true best may be slightly better still. The n-gram rows are scored on the first 20,000 test characters; the others on all 100,000.

## 2. Fusing a fixed rule with a learned one (`hybrid.py`)

Each cell carries learned channels and five bits. Every step the bits move by a fixed Wolfram rule and the learned rule reads them. Two seeds each, shorter training than above (2 epochs, so these numbers are comparable with each other and not with table 1).

| model | bits per character (two seeds) |
|---|---|
| neural CA alone | 2.785 (2.781, 2.790) |
| fused, bits held still (control) | 2.776 (2.775, 2.778) |
| fused with rule 60 | 2.781 (2.778, 2.784) |
| fused with rule 110 | 2.784 (2.779, 2.789) |
| neural CA alone, two-sided (69,532 weights) | 2.704 (2.696, 2.712) |

- **Fusion made no difference.** All four are within 0.01 of each other, which is the spread between seeds. The control with motionless bits is nominally the best, so whatever tiny effect exists comes from seeing the input bits again and not from the Wolfram rule.
- **Two-sided helps (0.08 bits)**, but that model has nearly twice the weights, so this run cannot say whether the gain is from reading both ways or from size.

## 3. Does it reason? (`reasoning.py`)

Four tasks where the answer for each cell needs a procedure carried along the input: running parity, binary addition, bracket matching, and chained inference (which cells follow from a known-true cell through unbroken links). Train on lengths 8 to 16, test on 16, 32 and 64. The number is the share of inputs answered with **every cell right**, mean of three seeds with the range in brackets.

**Parity**

| model | length 16 | 32 | 64 |
|---|---|---|---|
| neural CA | 1.000 | 0.043 (0.00-0.12) | 0.000 |
| fused, bits held still | 1.000 | 0.586 (0.28-0.83) | 0.165 (0.00-0.44) |
| fused with rule 60 | 1.000 | 0.195 (0.00-0.38) | 0.000 |
| fused with rule 110 | 1.000 | 0.080 (0.02-0.13) | 0.000 |
| conv net | 1.000 | 0.041 (0.02-0.06) | 0.000 |
| GRU | 1.000 | 1.000 | 1.000 |

**Addition**

| model | length 16 | 32 | 64 |
|---|---|---|---|
| neural CA | 1.000 | 1.000 | 0.999 |
| fused, bits held still | 1.000 | 0.920 (0.79-1.00) | 0.413 (0.23-0.68) |
| fused with rule 60 | 1.000 | 1.000 | 0.920 (0.76-1.00) |
| fused with rule 110 | 1.000 | 1.000 | 0.999 |
| conv net | 1.000 | 0.999 | 0.998 |
| GRU | 1.000 | 1.000 | 1.000 |

**Brackets**

| model | length 16 | 32 | 64 |
|---|---|---|---|
| neural CA | 1.000 | 0.876 (0.78-0.93) | 0.646 (0.34-0.84) |
| fused, bits held still | 0.999 | 0.872 (0.78-0.93) | 0.638 (0.45-0.82) |
| fused with rule 60 | 0.999 | 0.918 (0.89-0.95) | 0.741 (0.69-0.80) |
| fused with rule 110 | 1.000 | 0.896 (0.86-0.95) | 0.533 (0.14-0.86) |
| conv net | 0.999 | 0.811 (0.77-0.84) | 0.506 (0.43-0.57) |
| GRU | 0.999 | 0.963 (0.95-0.97) | 0.854 (0.77-0.91) |

**Chained inference**

| model | length 16 | 32 | 64 |
|---|---|---|---|
| neural CA | 1.000 | 0.948 (0.90-0.99) | 0.454 (0.17-0.93) |
| fused, bits held still | 1.000 | 0.968 (0.94-1.00) | 0.818 (0.75-0.89) |
| fused with rule 60 | 1.000 | 0.958 (0.92-1.00) | 0.800 (0.60-0.98) |
| fused with rule 110 | 1.000 | 0.962 (0.92-0.98) | 0.799 (0.66-0.87) |
| conv net | 1.000 | 0.958 (0.95-0.97) | 0.882 (0.81-0.93) |
| GRU | 1.000 | 1.000 | 0.998 |

- **Every model is perfect at the training length**, so a test at one length would have shown nothing. The longer inputs are the test.
- **The recurrent network learned the procedures.** It is right on essentially everything at four times the training length, except brackets (0.854), which needs unbounded counting.
- **The neural CA did not learn parity as a procedure.** It falls from 100% to 4% at double length. Parity needs one fact carried the whole way along the input, and the automaton evidently learned something tied to the lengths it saw.
- **Addition is the one clean success, with a caveat.** Carries in random sums are short (a carry chain of length k happens about once in 2^k positions), so a model that looks a few cells back gets nearly everything right. The fixed-depth conv net passing at 0.998 confirms this. The task as generated does not force long-range reasoning.
- **The Wolfram track gives no consistent help.** Rule 60 and rule 110 are sometimes above and sometimes below the control with motionless bits, and seed-to-seed ranges overlap almost everywhere. With three seeds, none of the differences among the four automaton variants is established.
- **Rule 60 does not solve parity**, though it is itself made of XOR. It computes XORs in a fixed triangular pattern, which is not the running parity the task asks for.

## What this says about the plan

1. A neural cellular automaton is a sound, small building block, and sharing one rule keeps it compact. That part of the idea holds.
2. Fusing in a fixed Wolfram rule has not shown any benefit in three experiments. Universality of rule 110 is a fact about what it can compute with a hand-built input, not about what a learner can get out of it.
3. The automaton's supposed advantage, running the same rule for longer on longer inputs, did not produce reasoning that extends to longer inputs. A plain recurrent network did. Before building further on the automaton, this is the thing to fix, and the parity test is the cheapest place to see whether a change has fixed it.
4. None of these beat character counts on text, so this is not yet a route to a better language model than the one `pslm` already has.

## Limits

Small models (32 to 64 channels), short training (1,500 steps for the reasoning tasks), two or three seeds, one text source, 8 characters of context. Larger settings could change the ranking; the length-generalisation failure on parity is large enough that I would expect it to survive. "Matrices with no fixed dimensionality" and field-style automata were not tested: I did not have a definition precise enough to implement. The reasoning tasks are checked against independent implementations in `side/tests/test_automata_tasks.py`.

## Run

    python3 scripts/fetch_refs.py                          # once, for the text
    python3 side/automata-language/ca_language.py          # about 35 minutes on two cores
    python3 side/automata-language/hybrid.py               # about 30 minutes
    python3 side/automata-language/reasoning.py            # about 60 minutes

Needs numpy and PyTorch. Raw numbers are in the three `*_results.json` files.
