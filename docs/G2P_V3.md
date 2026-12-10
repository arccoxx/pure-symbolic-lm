# Spelling-to-sound, v3

This is the headline spelling-to-sound number for the repository. It replaces the 24-word figure from held-out v2 as the thing to quote. The v2 rows stay in `benchmarks/results.jsonl` as history.

## Why v2 was not enough

Held-out v2 has 54 items. Thirty of them are phrasebook, ontology, and prefix or suffix cases that the core answers by lookup, so they score 1.000 by construction. The other 24 are short, common words (`cat`, `dog`, `fish`). The core gets 16 of those 24. A 24-word sample has a 95% interval of roughly 0.47 to 0.82, which is too wide to compare modes.

## The set

`data/heldout/g2p_v3.jsonl`, 5,000 words, sha256 in `data/heldout/g2p_v3.sha256`.

- `common`: 2,500 words drawn from the 4,869 words that are in both `data/stack/frequency_top5k.txt` and CMUdict.
- `random`: 2,500 words drawn from the other 112,205 CMUdict words. CMUdict is heavy in surnames and place names, so this stratum is too.
- The draw uses seed 20261209. `scripts/build_g2p_v3.py` rebuilds the file byte for byte from the sha256-pinned `cmudict.dict`.
- No word is an input in held-out v1, held-out v2, either train file, the cybernetic train file, or the stress set.
- `golds` lists every pronunciation CMUdict gives for the word. A prediction that equals any of them is correct. `gold` is the first.

## Scoring

- `exact`: the output equals a listed pronunciation. `unknown` counts as wrong.
- `answered`: outputs other than `unknown` or `contradiction`. The core abstains on any word its homograph table lists with two pronunciations, which is 505 of the 5,000.
- `when answered`: exact over the answered words only.
- `partial`: 1 minus phoneme edit distance over the longer string, best over the listed pronunciations.
- The interval is a 95% Wilson interval on `exact`.

## Result

Commit `af5d0fd`, x86 CPU, 2026-12-09. The log is `benchmarks/g2p_v3_results.jsonl` (append-only).

| mode | exact | 95% interval | common | random | partial | answered | when answered |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| symbolic (NRL 1976 rules) | 0.299 | 0.286 to 0.311 | 0.390 | 0.207 | 0.720 | 4495/5000 | 0.332 |
| cybernetic_v1 | 0.294 | 0.282 to 0.307 | 0.382 | 0.206 | 0.718 | 4494/5000 | 0.327 |
| cybernetic_reservoir | 0.049 | 0.044 to 0.056 | 0.055 | 0.044 | 0.185 | 4495/5000 | 0.055 |
| mlp (fit on 320 words) | 0.017 | 0.014 to 0.021 | 0.027 | 0.006 | 0.396 | 5000/5000 | 0.017 |
| aligned_backoff (fit on CMUdict minus v3) | 0.680 | 0.667 to 0.693 | 0.763 | 0.597 | 0.921 | 5000/5000 | 0.680 |

Added later on 2026-12-09, commit `67527e7`:

| mode | exact | 95% interval | common | random | partial | answered | when answered |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| cybernetic_reservoir_v2 | 0.003 | 0.002 to 0.005 | 0.005 | 0.001 | 0.092 | 4495/5000 | 0.003 |

This is the reservoir with fading memory (`docs/RESERVOIR_CORE.md`, last section). It is worse on spelling than version 1, because the spelling mode reads the reservoir through a 10-bit code and an exact-match table. The same substrate scores 0.912 on a signal task with a linear readout.

Symbolic exact by word length:

| letters | correct | words | exact |
| --- | ---: | ---: | ---: |
| 2 to 4 | 498 | 796 | 0.626 |
| 5 to 6 | 634 | 1669 | 0.380 |
| 7 to 8 | 249 | 1506 | 0.165 |
| 9 or more | 112 | 1029 | 0.109 |

What this says:

- The frozen core gets 0.299, not 0.852. On the common words it gets 0.390.
- Accuracy falls quickly with word length. The v2 words averaged 4.7 letters.
- No shipped mode beats the plain rules. `cybernetic_v1` is inside the same interval. The reservoir is far below.
- A table counted from a lexicon gets 0.680 on the same words. That gap, 0.299 to 0.680, is the target for any change to the rules.

## The baseline

`pslm/baselines/aligned_backoff.py` is table lookup with back-off over an aligned lexicon, the classical data-driven method for this task. It has no network and uses the standard library only.

1. Align each training word so every letter emits 0, 1, or 2 phonemes. The chunk probabilities are fit by expectation-maximisation.
2. Count the chunk each letter emitted under eight context windows, from four letters either side down to the letter alone.
3. For a new word, each letter takes the most frequent chunk for the widest window that was seen.

It was fit on 112,474 CMUdict words (19 more could not be aligned and were dropped). None of the 5,000 v3 words were in that training set. The table has 1,491,597 entries, about 18.6 MB as text, so it is far larger than the 2.4 MB stack. `AlignedBackoff.trace(word)` returns the window and count behind every letter, so each answer is auditable.

It is a baseline, not a ceiling. Published neural models on CMUdict do better than this.

## Running it

```bash
python3 -m pslm.bench.g2p_v3                               # modes that need no lexicon
python3 -m pslm.bench.g2p_v3 --cmudict /path/cmudict.dict  # also aligned_backoff
python3 -m pslm.bench.g2p_v3 --cmudict /path/cmudict.dict --append
```

`cmudict.dict` is not in git. Its URL is in `data/phoneme_map.json` and its sha256 is in `data/heldout/g2p_v3_manifest.json`. Fitting the baseline takes about 100 seconds on one CPU core.

`tests/test_g2p_v3.py` checks the sha256, the strata, that no earlier input is in the set, the scorer, the baseline on a toy lexicon, and that the last logged symbolic row reproduces.

## Known issues found while building this

- `load_cmudict` in `pslm/bench/cmu_map.py` does not strip the `# comment` that some CMUdict lines carry. Eight entries in `data/stack/homographs.jsonl` contain such a comment as part of a pronunciation (for example `aalborg`). The v2 train and held-out files are not affected. `load_cmudict_all` strips comments; the frozen files were left alone.
- The core answers `unknown` for all 505 v3 words that have a second listed pronunciation, including words like `government` where the two differ only slightly. That is by design. Those words are 10.1% of the set, so `exact` cannot go above 0.899 while the core abstains on all of them.

## The weighted transducer (added 2026-12-09)

Commit `393c2e8`. Same 5,000 words, same scoring, same training data as the back-off table (CMUdict primary entries minus the v3 words).

| mode | exact | 95% interval | common | random | partial | entries |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| symbolic (NRL 1976 rules) | 0.299 | 0.286 to 0.311 | 0.390 | 0.207 | 0.720 | hand-written |
| aligned_backoff | 0.680 | 0.667 to 0.693 | 0.763 | 0.597 | 0.921 | 1,491,597 |
| joint_transducer | 0.790 | 0.778 to 0.801 | 0.876 | 0.704 | 0.943 | 469,145 |

By word length:

| letters | back-off table | transducer | words |
| --- | ---: | ---: | ---: |
| 2 to 4 | 0.706 | 0.819 | 796 |
| 5 to 6 | 0.702 | 0.801 | 1,669 |
| 7 to 8 | 0.659 | 0.776 | 1,506 |
| 9 or more | 0.653 | 0.770 | 1,029 |

`pslm/g2p/joint.py` is the classical joint-sequence method. It has no network.

1. Align each training word so every letter emits 0, 1 or 2 phonemes. This reuses the alignment in `aligned_backoff`.
2. Treat a letter together with its phonemes as one arc label, such as `c|K`, `x|K S`, or `e|` for a silent e. There are 357 of them.
3. Count which label follows which history of up to four labels. The estimate is Witten-Bell interpolation, which has nothing to tune.
4. For a new word, find the cheapest path: one arc per letter, each arc costing minus the log of its probability, searched with a beam that merges paths ending in the same history.

That is a weighted finite-state transducer. Its states are label histories, and each arc reads a letter and writes phonemes.

Why it beats the table by 11 points with a third of the entries: the table decides each letter from the letters around it. The transducer decides each letter from the sounds it has already chosen, and scores the whole word at once. So it cannot give a word two stressed-looking vowels that never occur together, and one doubtful letter can be settled by the letters after it.

The history length was chosen on 3,520 development words cut from the training dictionary: 3, 4, 5, 6 and 8 labels gave 0.589, 0.681, 0.691, 0.688 and 0.675. The v3 set was scored once.

What it still gets wrong, from the 1,050 misses:

- Reduced vowels: `ability` comes out with `IH` where the dictionary has `AX`. Many of these are close calls that speakers also vary on.
- Names: `giacobbe`, `mccarren`. The random stratum is full of them.

`JointTransducer.explain(word)` returns one row per letter: the sounds, the cost in bits, and how long a history was found in training. For `phone`: `p` gives `F` (8.6 bits, because `p` usually says `P`), `h` is silent (0 bits, forced once `p` said `F`), `o` gives `OW`, `n` gives `N`, `e` is silent.

How this relates to `vendor/transcriptor`: that code is a deterministic, unweighted Mealy machine. It cannot do this task as it stands, because spelling needs several candidate arcs per letter and a way to choose between them. The transducer here is the weighted, non-deterministic kind. It lives in `pslm/g2p` and the vendored copy is unchanged.

For scale: published joint-sequence systems report roughly three quarters of whole words right on CMUdict. Those figures use different test words and usually score stress marks too, so they are not directly comparable with 0.790 here, where stress is not scored and any listed pronunciation counts.

It is slower than the table: about 6 ms per word against 0.02 ms, in pure Python.
