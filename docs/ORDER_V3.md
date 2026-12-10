# Word order, round three: the ceiling, and a Bayesian mixture

Two questions on the same held-out set as `docs/ORDER_V1.md` and `docs/REFS.md` (1,423 phrases, chance 5.2%).

1. How high can a table of this kind go at all?
2. Does a Bayesian mixture of a three-word and a two-word model get closer, with no neural network?

Commit `5e376b4`, 2026-12-09. Log: `benchmarks/order_v3_results.jsonl`.

## Result

| model | exact | 95% interval | 3 words | 5 words | 8 words |
| --- | ---: | --- | ---: | ---: | ---: |
| two-word table + thesaurus (best of round two) | 0.429 | 0.404 to 0.455 | 0.695 | 0.378 | 0.129 |
| three-word mixture | 0.448 | 0.422 to 0.474 | 0.639 | 0.415 | 0.226 |
| three-word mixture + thesaurus | 0.464 | 0.438 to 0.490 | 0.663 | 0.441 | 0.210 |
| ceiling: two-word table that has seen the answers | 0.677 | 0.652 to 0.701 | 0.900 | 0.674 | 0.306 |
| ceiling: three-word mixture that has seen the answers | 0.947 | 0.934 to 0.958 | 0.965 | 0.941 | 0.935 |

The last two rows are not results. They are oracles.

## The ceilings

An oracle is the same model trained on the same text plus the held-out phrases themselves. It has seen every answer. Its score is the most a model of that shape can reach on this test.

- A two-word table tops out at 67.7%. Even when every held-out pair is in the table, 460 of the 1,423 phrases still come back in the wrong order, because another ordering of the same words scores higher pair by pair. No amount of text lifts a two-word table above that. On 8-word phrases its ceiling is 31%.
- A three-word model tops out at 94.7%. So a count-based model with no network can represent 90% on this test. What it lacks is not capacity. It lacks having seen the right three-word patterns.

The distance from 46.4% to 94.7% is therefore a generalisation gap: the real model has to order phrases it has not seen, and the oracle only has to remember.

## The mixture

`pslm/order/trigram.py`. The estimate is the posterior mean under a hierarchical Dirichlet prior:

    P(c | a, b) = ( count(a, b, c) + strength * P(c | b) ) / ( count(a, b) + strength )

It is a Bayesian mixture of a three-word model and the two-word table. When the pair `a b` was never seen, it is exactly the two-word estimate. When the pair was seen often, the three-word count takes over. `strength` is how many observations the prior is worth. The search over orderings is exact, as before.

`strength` was chosen on the development split (633 training phrases): 0.25, 1, 4, 16, 64, 256, 1024 gave 0.455, 0.457, 0.469, 0.480, 0.493, 0.490, 0.483. The first run stopped at 16, the best value was at that edge, so the grid was extended and the run repeated. The choice used the development split both times. 64 is a strong prior: trust the two-word table until a three-word pattern has been seen many times.

Against the two-word table with thesaurus, on the held-out set:

- Three-word mixture with thesaurus: 660 correct against 611. It gains 128 phrases and loses 79 (exact sign test, p = 0.0008).
- Three-word mixture without thesaurus: 637 against 611, gains 126 and loses 100 (p = 0.10). Not clearly different.
- It helps long phrases and hurts short ones. 8-word phrases go from 12.9% to 21.0%. 3-word phrases go from 69.5% to 66.3%.

## Where the whole thing stands

| step | exact |
| --- | ---: |
| one follow-table, 5,633 phrases | 0.260 |
| + two dictionaries, examples, idioms | 0.409 |
| + thesaurus | 0.429 |
| + three-word Bayesian mixture | 0.464 |
| ceiling for a three-word model | 0.947 |

## What would close the gap

Ranked by how directly the measurements point at them:

1. Word classes. The oracle shows three-word patterns are enough. The real model has seen too few of them. "Article, adjective, noun" is one pattern that stands for millions of word triples. Parts of speech are in the dictionaries already loaded.
2. Text that looks like the test. The Wikipedia-style phrases are at 30%; nearly all the training text is dictionary definitions.
3. A proper mixture over more than two models (context-tree weighting is the standard Bayesian one).

None of these is a neural network.

## Limits

- 90% on unseen phrases may still be out of reach: some bags of words have more than one good order, and exact match counts only the original. The oracle does not measure that.
- One task. Word order only.
- The prior strength was chosen on 633 phrases; neighbouring values differ by less than the noise.

## Round four: ConceptNet, three thesauri voting, and count-based embeddings

Commit `5b5c062`, log `benchmarks/order_v4_results.jsonl`, runner `python3 -m pslm.bench.order_v4`. Same text and same three-word mixture as above. Only the source of related words changes. The option was chosen on the development split.

| related words from | dev | held-out exact | gained / lost against Moby | p |
| --- | ---: | ---: | --- | ---: |
| Moby thesaurus | 0.493 | 0.464 | | |
| WordNet synonyms | 0.487 | 0.464 | 29 / 29 | 1 |
| ConceptNet (top 5,000 words) | 0.479 | 0.460 | 29 / 35 | 0.53 |
| all three, union | 0.487 | 0.468 | 21 / 15 | 0.41 |
| two of the three agree | 0.490 | 0.462 | 19 / 22 | 0.76 |
| neighbours from the training text | 0.496 | 0.476 | 44 / 26 | 0.041 |
| Moby + neighbours (chosen) | 0.501 | 0.476 | 28 / 11 | 0.009 |

- The three thesauri are interchangeable here. Moby, WordNet and ConceptNet all land within noise of each other, and neither their union nor two-of-three agreement is different.
- ConceptNet did not add anything. This is the pruned set in `data/stack`: 4,847 words and the RelatedTo and IsA relations. The full ConceptNet is larger; it was not tested.
- Count-based embeddings help a little. "Neighbours" uses no thesaurus: each word is the vector of what precedes and follows it in the training text, weighted by PPMI, and its related words are the 20 nearest by cosine. With Moby it gets 677 of 1,423, against 660 (gains 28, loses 11, p = 0.009).
- The gain is 1.2 points. Related words, from any source, are not what is holding this model back.

ConceptNet Numberbatch, the pretrained embeddings, could not be downloaded on the build machine, so it is untested. Two things to know before adding it: it was built partly from word2vec and GloVe, which are trained networks, so it is not a no-network component; and the count-based neighbours above are the same idea built from this repository's own text.

Updated standing:

| step | exact |
| --- | ---: |
| one follow-table, 5,633 phrases | 0.260 |
| + two dictionaries, examples, idioms | 0.409 |
| + thesaurus | 0.429 |
| + three-word Bayesian mixture | 0.464 |
| + count-based neighbours | 0.476 |
| ceiling for a three-word model | 0.947 |

## Round five: word classes found by induction

Commit `20079e0`, log `benchmarks/order_v5_results.jsonl`, runner `python3 -m pslm.bench.order_v5`.

Nothing about the classes is written by hand. Each word is the vector of what precedes and follows it in the training text. The vectors are clustered (spherical k-means, fixed seed). The 150 most frequent words keep a class of their own. A class model counts three-class patterns, and the three-word mixture backs off to a blend of that and the two-word table. The number of classes (100 or 400) and the blend weight (0.3 or 0.6) were chosen on the development split: 100 classes, weight 0.6.

| model | exact | 95% interval | 3 words | 5 words | 8 words |
| --- | ---: | --- | ---: | ---: | ---: |
| three-word mixture + related words (round four) | 0.476 | 0.450 to 0.502 | 0.674 | 0.452 | 0.234 |
| the same + induced word classes | 0.505 | 0.479 to 0.530 | 0.686 | 0.485 | 0.258 |

718 of 1,423 against 677: gains 109 phrases, loses 68 (exact sign test, p = 0.003). 24,610 words were clustered.

Some of the classes it found, most frequent members first:

- black, acid, green, hard, blue, dark, brown, edible
- take, move, go, come, turn, hold, play, bring
- side, substance, end, wood, instrument, ground, piece, iron
- your, good, high, various, our, different, little, general

The first is properties, the second is verbs of motion and handling, the third is concrete nouns. Nobody told it what an adjective or a verb is. The classes are not clean: the fourth mixes possessives with adjectives, because both come before a noun.

Standing after five rounds:

| step | exact |
| --- | ---: |
| one follow-table, 5,633 phrases | 0.260 |
| + two dictionaries, examples, idioms | 0.409 |
| + thesaurus | 0.429 |
| + three-word Bayesian mixture | 0.464 |
| + count-based neighbours | 0.476 |
| + induced word classes | 0.505 |
| ceiling for a three-word model | 0.947 |

## Round six: English Wiktionary

Commit `be106f0`, log `benchmarks/order_v6_results.jsonl`, runner `python3 -m pslm.bench.order_v6`. The model and every setting are those of round five. Nothing was retuned. Only the training text changes.

| training text | phrases | exact | 95% interval | Wikipedia phrases | Webster phrases | 3 words | 8 words |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| round-five text | 670,224 | 0.505 | 0.479 to 0.530 | 0.385 | 0.530 | 0.686 | 0.258 |
| + Wiktionary definitions, examples, idioms | 1,678,027 | 0.517 | 0.491 to 0.543 | 0.460 | 0.529 | 0.651 | 0.298 |

- Overall the change is not established: 736 of 1,423 against 718, gaining 127 phrases and losing 109 (p = 0.27). Two and a half times the text moved the total by about one point.
- It helps where the earlier text was thin. On the 252 Wikipedia-style phrases it goes from 38.5% to 46.0%. On the Webster-style phrases it does nothing.
- It helps long phrases and hurts 3-word ones, the same pattern as the three-word mixture.
- The leak rule dropped 10,075 Wiktionary clauses. Wiktionary imported many Webster 1913 definitions, so this mattered.
- The settings were chosen for the smaller text. Retuning the prior strength on the development split might find more; that was not done here.

More text of the same kind is running out of return. The measurements point at structure, not volume.

Standing after six rounds:

| step | exact |
| --- | ---: |
| one follow-table, 5,633 phrases | 0.260 |
| + two dictionaries, examples, idioms | 0.409 |
| + thesaurus | 0.429 |
| + three-word Bayesian mixture | 0.464 |
| + count-based neighbours | 0.476 |
| + induced word classes | 0.505 |
| + Wiktionary (not a clear gain) | 0.517 |
| ceiling for a three-word model | 0.947 |
