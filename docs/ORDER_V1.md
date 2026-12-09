# Word order from a bag of words, v1

The task: take a phrase, throw away its order, and put the words back. Every phrase is its own test with a known answer, so no labels are needed.

This is the repository's first measurement of anything above the single word. It is a test of word order only. It does not generate text.

## The set

`data/order/order_v1_train.jsonl` (5,633 phrases) and `data/order/order_v1_heldout.jsonl` (1,423 phrases). `scripts/build_order_v1.py` rebuilds both from `data/stack`, and their sha256 are in `data/order/order_v1_manifest.json`.

- Sources: English Wikipedia short descriptions (252 held-out), and clauses cut from the Webster 1913 glosses (1,171 held-out). The glosses in the stack are truncated, so some Webster clauses are fragments such as `as he was aware of the`.
- A phrase has 3 to 8 words. Duplicates are removed across both sources, so no held-out phrase is in training.
- A phrase is held out when the first byte of its sha256 is below 51, about 20%.

## The method

`pslm/order/table.py`. One table: how many times word B directly followed word A in the training phrases, with a start and an end marker. 19,048 entries. No network.

To order a bag, every ordering is scored as the sum of one score per neighbouring pair, and the best total wins. The search is exact (dynamic programming over subsets), so the answer is the best ordering the table allows. The bag is sorted alphabetically first, so the answer cannot depend on the order the words arrived in.

`explain(table, ordered)` returns each neighbouring pair with the training count behind it.

## Result

Commit `f9b848c`, 2026-12-09. Log: `benchmarks/order_v1_results.jsonl` (append-only).

| method | exact | 95% interval | neighbours kept | descriptions | webster |
| --- | ---: | --- | ---: | ---: | ---: |
| follow-table | 0.260 | 0.238 to 0.283 | 0.502 | 0.119 | 0.290 |
| alphabetical order | 0.051 | 0.041 to 0.064 | 0.236 | 0.008 | 0.061 |
| random order, computed | 0.052 | | | | |

By phrase length, follow-table:

| words | correct | phrases | exact |
| ---: | ---: | ---: | ---: |
| 3 | 187 | 341 | 0.548 |
| 4 | 94 | 311 | 0.302 |
| 5 | 47 | 270 | 0.174 |
| 6 | 26 | 214 | 0.121 |
| 7 | 13 | 163 | 0.080 |
| 8 | 3 | 124 | 0.024 |

What this says:

- The table puts 26.0% of phrases back exactly, five times the chance rate of 5.2%. It keeps half of the true neighbours.
- It falls fast with length: 55% at three words, 2% at eight. An 8-word phrase has 40,320 orderings.
- It is much weaker on the Wikipedia descriptions (11.9%) than on the Webster clauses (29.0%). Four fifths of the training phrases are Webster clauses, so the table knows that style.
- The training text is small: 5,633 phrases. That, more than the method, is the limit here.

Typical misses:

| truth | answer |
| --- | --- |
| a belief option or doctrine | belief option or doctrine a |
| a movement of the muscles of the face | a movement of the face muscles of the |
| as a dirty fellow | as dirty fellow a |

The table knows which words like to be neighbours. It does not know that an article starts a noun phrase. That is grammar, and it is the next level up.

## Running it

```bash
python3 -m pslm.bench.order_v1            # print the table
python3 -m pslm.bench.order_v1 --append   # also append to the log
```

It takes under a second. `tests/test_order_v1.py` checks the split, the counts, that the search matches brute force, and that the logged run reproduces.

## What would raise the number

1. More training text. Idiom and phrase books fit directly: each phrase is one more row.
2. Word classes. Score "article then noun" as a pattern, so a pair of words never seen together can still be ordered.
3. Three-word windows, once there is enough text to count them.

## Update, 2026-12-09

Item 1 was tried with reference sources (two dictionaries, usage examples, idioms) and a thesaurus. Exact recovery on this same held-out set rose from 0.260 to 0.429. See `docs/REFS.md`.
