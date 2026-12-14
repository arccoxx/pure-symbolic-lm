# side/

Work kept apart from `pslm`. Nothing here changes anything under `pslm/`, and `pslm` does not import any of it. Each `*-models` folder is a complete package with its own README, tests and install file, ready to be moved into a repository of its own.

| folder | what it is | tests |
|---|---|---:|
| [solomonoff-models](solomonoff-models/README.md) | Solomonoff's induction in its computable forms, with a measured answer to "can a network stand in for the uncomputable mixture" | 20 |
| [kolmogorov-models](kolmogorov-models/README.md) | Complexity by compression, model choice by description length, the K-S test, Markov chains, Kolmogorov-Arnold models | 13 |
| [shannon-models](shannon-models/README.md) | Entropy, language sources, codes, channels, and Shannon's machines | 18 |
| [dartmouth-models](dartmouth-models/README.md) | One working model per line of thought at the 1956 Dartmouth project | 22 |
| [ai_origins](ai_origins/__init__.py) | The four libraries behind one import, with a searchable catalogue of all 52 models | 4 |
| [apply_to_pslm](apply_to_pslm/README.md) | A Solomonoff-style mixture over pslm's existing next-word predictors | |
| [automata-language](automata-language/README.md) | All 256 Wolfram rules, a neural cellular automaton and the two fused, tested on text and on four reasoning tasks at longer lengths than trained | 8 |
| [evolvable-logic](evolvable-logic/README.md) | An evolutionary loop against random search at building a 2-bit adder from NAND gates, every candidate checked exhaustively | 5 |
| [generality](generality/README.md) | One scale for the three pslm tests, with each method family's mean and weakest skill | 5 |
| [voice-count](voice-count/README.md) | Counts how many different pitches sound at once in a WAV file | 9 |
| [wave-features](wave-features/README.md) | Sine waves, spike trains, square waves and ReLU compared as the only nonlinearity | |

Every model has the same kind of interface: `Model(...).fit(data)`, then `predict`, `predict_proba`, `score` or `generate`. All four packages run on the standard library; PyTorch is needed only for the two network classes.

## One library for all four

    pip install -e side                     # all four, plus the ai_origins umbrella
    python -m ai_origins                    # list every model
    python -m ai_origins entropy            # search

```python
import ai_origins as ao

ao.solomonoff.ContextTreeWeighting(8).fit("011011011011").predict_proba()
ao.shannon.entropy("hello world")
ao.kolmogorov.ncd(text_a, text_b)
ao.dartmouth.prove("(p -> q) -> (~q -> ~p)").proof

ao.find("entropy")           # search names, people, kinds and summaries
ao.by_person("Shannon")
ao.get("Pandemonium")        # the class itself
print(ao.table())            # the whole catalogue as a table
```

Each library can still be installed alone, for example `pip install -e side/solomonoff-models`.

## The question behind all of this

Can a model that is intractable to compute be synthesised instead, so that the intractable becomes possible?

**Short answer.** Where the intractable sum has structure, yes, exactly, and this is old and reliable. Where it does not, no method gets around it, and a trained network only moves the cost to somewhere less visible.

**What was measured.**

1. A sum over more than 2^(2^(D-1)) models computed exactly by a recursion over D + 1 numbers, and checked against the brute-force sum (context-tree weighting, `solomonoff-models`).
2. 187,013 programs that turn out to be 720 distinct behaviours (`solomonoff-models`).
3. Three kinds of network trained to imitate the program mixture: equal to the exact answer on data like their training data (0.96 against 0.95 bits), and worse than a coin flip on data from longer programs (36 to 51 bits against 32) (`solomonoff-models`).
4. A Bayes mixture over pslm's own word predictors that matches the best one without a tuning split, and gains almost nothing beyond it (`apply_to_pslm`).
5. Wave units and spike-train units that learn as well as ReLU units with a closed-form readout (`wave-features`).

**What the four bodies of work say together.**

- Solomonoff: the ideal predictor exists, has a proof of how little it can be wrong, and cannot be computed. Every practical method is that predictor restricted to a class you can enumerate.
- Kolmogorov: the ideal measure of structure exists and cannot be computed. A compressor gives an upper bound, never the value.
- Shannon: the limits can be computed exactly without enumerating the schemes that reach them. Capacity is a property of the channel.
- Dartmouth: five different tricks for not enumerating everything (reduce a difference, remember results, vote in parallel, prefer short descriptions, let instability select), each of which works on problems shaped for it.

The common pattern in everything that worked: find a summary that can be combined piece by piece (a node's weighted probability, a count table, a channel's transition matrix), and compute with summaries. When such a summary exists and stays small, an exponential job becomes a linear one. When it does not, the job stays exponential however it is dressed.

**Assumptions that break.** Solomonoff's setting drops the usual machine-learning assumptions (independent samples, a fixed model family, a held-out test) and replaces them with one: the world is computable and simple things are more likely. In exchange it gives up computability. The synthesis idea quietly assumes that the cost is in adding things up. The cost is in running the programs, and no amount of clever adding touches that.

## Not done, and why

- **The repositories were not created.** This session cannot create GitHub repositories, so `solomonoff-models` and the others are folders here.
- **The Dartmouth material in this account** is a research note in the Eurorack-Onwards repository, not code. `dartmouth-models` implements the pieces that note lists as unwritten.
- **"Every model" is not achieved** for anyone. Each package README lists what is missing.
- **Network experiments are small**: one seed, small networks, a few thousand steps.

- `spectral-decoder/`: a trained decoder from voice codes to spectra, with pitch, sound and grid-scheme outputs; synthetic voices only (see its README).
