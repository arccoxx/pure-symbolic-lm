# side/

Work kept apart from `pslm`. Nothing here changes anything under `pslm/`, and `pslm` does not import any of it. Each `*-models` folder is a complete package with its own README, tests and install file, ready to be moved into a repository of its own.

| folder | what it is | tests |
|---|---|---:|
| [solomonoff-models](solomonoff-models/README.md) | Solomonoff's induction in its computable forms, with a measured answer to "can a network stand in for the uncomputable mixture" | 20 |
| [kolmogorov-models](kolmogorov-models/README.md) | Complexity by compression, model choice by description length, the K-S test, Markov chains, Kolmogorov-Arnold models | 13 |
| [shannon-models](shannon-models/README.md) | Entropy, language sources, codes, channels, and Shannon's machines | 18 |
| [dartmouth-models](dartmouth-models/README.md) | One working model per line of thought at the 1956 Dartmouth project | 18 |
| [apply_to_pslm](apply_to_pslm/README.md) | A Solomonoff-style mixture over pslm's existing next-word predictors | |
| [wave-features](wave-features/README.md) | Sine waves, spike trains, square waves and ReLU compared as the only nonlinearity | |

Every model has the same kind of interface: `Model(...).fit(data)`, then `predict`, `predict_proba`, `score` or `generate`. All four packages run on the standard library; PyTorch is needed only for the two network classes.

    pip install -e side/solomonoff-models
    python -c "from solomonoff_models import ContextTreeWeighting as C; print(C(8).fit('011011011011').predict_proba())"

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
- **No Dartmouth repository was found** in the account, so `dartmouth-models` was built from the historical record.
- **"Every model" is not achieved** for anyone. Each package README lists what is missing.
- **Network experiments are small**: one seed, small networks, a few thousand steps.
