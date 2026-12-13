# A small generality scorecard

"General intelligence" can be defined exactly (Legg and Hutter's equation) and cannot be computed. What can be computed is the same idea with the score named: pick a set of tasks, put every method on one scale, and look at its weakest task. This does that for the three tests already in this repository. Nothing was rerun; the script reads the recorded results.

Scale: `skill = (score − chance) / (1 − chance)`, so 0 is guessing and 1 is perfect. A method with no model for a task scores 0 there.

| method family | sound | order | meaning | mean skill | weakest skill |
|---|---:|---:|---:|---:|---:|
| hand-written rules only | 0.299 | none | none | 0.100 | 0.000 (order) |
| counts, first version | 0.680 | 0.260 | 0.159 | 0.353 | 0.158 (meaning) |
| counts, best recorded | 0.790 | 0.517 | 0.258 | 0.513 | 0.258 (meaning) |
| small neural network | 0.017 | none | none | 0.006 | 0.000 (order) |

Sound is the share of 5,000 words pronounced exactly right. Order is the share of 1,423 scrambled phrases restored exactly (chance 0.051). Meaning is the share of 2,271 definitions where the first guess is the right word, out of 3,015 candidates (chance 0.0003).

## What it shows

- **Counting is the only family here that does all three**, and its generality is set by meaning: 0.258. Improving pronunciation further would raise the mean and leave the weakest skill where it is.
- **The work done so far raised every task**, from a mean of 0.353 to 0.513, and the weakest from 0.158 to 0.258.
- **The rules and the small network are specialists or unfinished.** Neither has anything for order or meaning.

## What it does not show

- **It is one method, three separately built models.** The sound table, the order table and the meaning ranker share an approach and no parameters. A single model that does all three is the next step, and it is not built.
- **Three tasks are not "all tasks".** A method can be general across these and useless elsewhere. No finite set of tests escapes this; the set only gets wider.
- **Perfect is not always reachable.** Some scrambled phrases have more than one sensible order; a three-word table that has seen the answers gets 0.947, not 1.
- **The neural row is thin.** One small baseline on one task. It says the repository has no neural contender, not that neural methods are weak.

Run: `python3 side/generality/scorecard.py`. Where a setting was tuned, the run chosen on the dev split is used, never the best test number.
