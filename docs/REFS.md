# Reference sources: many dictionaries, thesauri, idiom lists and phrase books

The repository can now read any number of reference sources through one object, and there is a measurement of whether they help.

## Result first

Task: word order on the frozen order_v1 held-out set (1,423 phrases, chance 5.2%; see `docs/ORDER_V1.md`). Only the training text changes. Commit `dc29c9c`, 2026-12-09, log `benchmarks/order_v2_results.jsonl`.

| training text | phrases | exact | 95% interval | Wikipedia phrases | Webster phrases |
| --- | ---: | ---: | --- | ---: | ---: |
| base (order_v1 training phrases) | 5,633 | 0.260 | 0.238 to 0.283 | 0.119 | 0.290 |
| base + Webster 1913 definitions | 383,205 | 0.377 | 0.353 to 0.403 | 0.183 | 0.419 |
| base + WordNet definitions | 242,895 | 0.335 | 0.311 to 0.360 | 0.306 | 0.342 |
| base + WordNet usage examples | 53,619 | 0.291 | 0.268 to 0.315 | 0.175 | 0.316 |
| base + idioms and phrase book | 7,404 | 0.259 | 0.237 to 0.283 | 0.115 | 0.290 |
| base + both dictionaries | 620,467 | 0.405 | 0.380 to 0.431 | 0.298 | 0.428 |
| base + everything | 670,224 | 0.409 | 0.384 to 0.435 | 0.298 | 0.433 |
| base + thesaurus only | 5,633 | 0.318 | 0.294 to 0.342 | 0.194 | 0.344 |
| base + everything + thesaurus | 670,224 | 0.429 | 0.404 to 0.455 | 0.306 | 0.456 |

What it says:

- More reference material helps a lot. Exact recovery goes from 26.0% to 42.9%, which is 370 to 611 phrases of 1,423.
- Two dictionaries beat either one. Webster alone gives 37.7%, WordNet alone 33.5%, both 40.5%. They cover different ground: WordNet nearly triples the score on the Wikipedia phrases (11.9% to 30.6%), and Webster helps most on the Webster phrases.
- The thesaurus helps on its own account. With the same text, adding it gains 42 phrases and loses 13 (exact sign test, p = 0.0001). On the small base table it gains 127 and loses 45.
- Agreement between thesauri did not beat using one. On the development split, words that both thesauri list scored 0.434, and Moby alone scored 0.439. Voting is implemented (`synonyms(word, min_sources=2)`); here it did not pay.
- The idiom list and the 16-phrase phrase book changed nothing: 369 against 370. That is 1,771 short phrases against 620,000 dictionary clauses, and the test phrases are definitions, not idioms. This is not evidence that idiom books are useless. It is evidence that this test cannot see them. An idiom test would.
- Long phrases are still hard: 69% at three words, 13% at eight.

## The leak rule

The held-out Webster phrases were cut from Webster glosses, and the full Webster text contains those glosses. So a reference clause is dropped when:

- it contains a held-out phrase as a run of words, or
- it is itself a run of two or more words inside a held-out phrase.

That removed 10,860 of 675,451 clauses in the "everything" condition. The Wikipedia column is the cleaner evidence, because none of the added sources is Wikipedia.

## How the thesaurus is used

`SynonymTable` in `pslm/bench/order_v2.py`. For a pair A then B it adds two estimates to the count: what follows words like A, and how often A precedes words like B. Up to 20 synonyms per word, the ones the table has seen most. With weight 0 it is exactly the plain table.

The weight, the thesaurus, and the agreement threshold were chosen on a development split of 633 training phrases, from a grid of 12. The held-out set was scored once, with the chosen setting (weight 8, Moby, no agreement required).

## The sources

`data/refs/registry.json`. Each entry has a name, its kinds, a licence, and either a URL with a sha256 or a local file.

| source | kinds | rows | licence |
| --- | --- | --- | --- |
| webster1913 | dictionary | 102,118 words | public domain |
| oewn2024 | dictionary, thesaurus, examples | 151,077 words, 112,638 words, 49,612 examples | CC BY 4.0 |
| moby | thesaurus | 30,259 words | public domain |
| magpie | idioms | 1,756 idiom types | CC BY 4.0 |
| repo_phrasebook | phrasebook | 16 phrases | written for this repository |
| conceptnet_top5k | thesaurus (related words) | 4,847 words | CC BY-SA 4.0 |
| wiktionary_en | dictionary, thesaurus, examples, idioms | 607,686 words, 118,596 words, 92,708 examples, 14,464 idioms | CC BY-SA 4.0 and GFDL |

The remote sources are about 80 MB normalised and are not in git. `python3 scripts/fetch_refs.py` downloads each, checks its sha256, and writes `data/refs/cache/norm/`. From MAGPIE only the list of idiom types is read; its sentences come from the British National Corpus and are never stored.

No open-licence phrase book was reachable from the build machine, so that kind has only the repository's own 16 phrases.

## Using it

```python
from pslm.refs import References
refs = References()
refs.definitions("bank")          # {"webster1913": [21 senses], "oewn2024": [18 definitions]}
refs.synonyms("big")              # {"large": 2, "great": 2, ..., "ample": 1, ...}  value = thesauri that agree
refs.synonyms("big", min_sources=2)
refs.phrases("idioms")            # [("magpie", "a hair's breadth"), ...]
```

## Adding a source

A typed-in idiom book or phrase book: put one phrase per line in `data/refs/local/NAME.idioms.jsonl` as `{"p": "kick the bucket"}`, and add an entry to the registry with `"local"` set to that path. A dictionary is `{"w": "bank", "defs": ["...", "..."]}` per line and a thesaurus is `{"w": "big", "syn": ["large", "huge"]}`. Nothing else changes: every loader and the benchmark read the registry.

A remote source in a new format needs one parser function in `pslm/refs/registry.py`.

Check the licence before adding a scanned book. A modern idiom dictionary is under copyright. Typing in the phrases for your own experiments is one thing; committing the book's text to a public repository is another.

## Limits

- One task. The gain is measured on word order only. Spelling-to-sound does not use these sources.
- The test phrases are dictionary-style text, and most of the added text is dictionary text. A test built from ordinary sentences would be a harder and fairer measure.
- The thesaurus setting was chosen on 633 development phrases. Differences of half a point on that split are within noise.

## Update: a third related-words source

`conceptnet_top5k` was added later the same day, so three sources can now vote on related words. It made no measurable difference to word order; see the last section of `docs/ORDER_V3.md`.

## Update: Wiktionary

`wiktionary_en` is the wiktextract dump from kaikki.org: 3.4 GB raw, read line by line, about 96 MB normalised. Each dictionary row also carries the word's parts of speech. `refs.definitions("bank")` now returns 21 Webster senses, 18 WordNet definitions and 42 Wiktionary definitions, and four sources vote on related words. Its effect on word order is in the last section of `docs/ORDER_V3.md`: a clear gain on Wikipedia-style phrases, none overall.

kaikki.org replaces the dump whenever Wiktionary is re-extracted. The sha256 check will then fail, and the pin in the registry must be updated.
