# Applying the mixture idea to pslm

`mixture_lm.py` reads thirteen next-word predictors out of the table `pslm.bench.lm_v1` already builds (0 to 3 words of history, caution 1, 2, 4, 8) and combines them. Nothing under `pslm/` is changed. Results are appended to `mixture_lm_results.jsonl`.

| held-out set | words | best single predictor, chosen on dev | Bayes mixture, no dev split | switching mixture |
|---|---:|---:|---:|---:|
| usage examples | 26,344 | 8.677 | 8.678 | 8.647 |
| definitions | 8,457 | 7.247 | 7.247 | 7.209 |

Bits per word, lower is better.

What this shows:

- The Bayes mixture matches the dev-chosen predictor to three decimals without using the dev split at all. That is Solomonoff's bound doing its job: the mixture can lose at most log2(13) = 3.7 bits in total against the best predictor, over tens of thousands of words.
- The switching mixture gains 0.03 to 0.04 bits per word, under half a percent. The switching rate was chosen on dev, and dev kept preferring the largest rate offered (0.1 in the first run, then 0.5 after the grid was widened). A rate near 1 is a plain average of the predictors at every word, so the small gain comes from averaging and not from following different predictors in different places.
- So the choice among these predictors is not what limits the word model. They share one table of counts and make the same mistakes. A real gain would need a predictor that knows something the others do not.

Run: `python3 scripts/fetch_refs.py` once, then `python3 side/apply_to_pslm/mixture_lm.py`. It needs about 5 GB of memory and fifteen minutes.
