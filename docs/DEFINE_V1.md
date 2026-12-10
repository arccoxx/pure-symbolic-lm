# Definition to word, v1

The task: read a definition the model has never seen, and name the word it defines. This is the repository's first test of meaning. The spelling test asks how a word sounds, and the word-order test asks how words line up. This one asks what a word means.

## The set

`data/define/define_v1.jsonl`, built by `scripts/build_define_v1.py`.

- 3,015 candidate words. Each is one of the 5,000 most frequent words, has three letters or more, and has an entry in all three dictionaries.
- The query for a word is its first definition in Open English WordNet (CC BY 4.0).
- The model never reads WordNet. It knows each candidate only from Webster 1913 and Wiktionary, and optionally from the related-word lists of Moby and Wiktionary.
- A query was dropped if it contains the word itself (160), or if its words appear as one run inside a Webster or Wiktionary definition of that word (77).
- 744 words are the dev split, used to choose settings. 2,271 are the test.

For every query the model ranks all 3,015 candidates. Guessing gets the right word first 0.03% of the time.

## The method

`pslm/bench/define_v1.py`. Counting only. Each candidate is the bag of words in its definitions. A query is scored against every bag with BM25, the standard word-overlap score: shared rare words count for more, and long entries are not favoured for being long. The two BM25 constants are the usual ones and were not tuned.

## Result

Commit `ac16d24`, 2026-12-09. Log: `benchmarks/define_v1_results.jsonl`.

| what the model knows | right word first | 95% interval | in the top 10 | in the top 100 | median rank |
| --- | ---: | --- | ---: | ---: | ---: |
| Webster only | 0.159 | 0.144 to 0.174 | 0.426 | 0.626 | 24 |
| Wiktionary only | 0.225 | 0.208 to 0.242 | 0.483 | 0.678 | 12 |
| both dictionaries | 0.264 | 0.246 to 0.282 | 0.558 | 0.763 | 6 |
| both + stemming | 0.268 | 0.250 to 0.287 | 0.568 | 0.775 | 6 |
| both + stemming + related words | 0.266 | 0.248 to 0.285 | 0.590 | 0.811 | 5 |
| both + stemming + related words, weight 3 | 0.242 | 0.225 to 0.260 | 0.557 | 0.799 | 7 |
| both + stemming + related words + one hop, 0.2 (chosen on dev) | 0.258 | 0.241 to 0.277 | 0.588 | 0.812 | 5 |
| both + stemming + related words + one hop, 0.5 | 0.250 | 0.233 to 0.268 | 0.587 | 0.812 | 6 |

What it says:

- From an unseen definition, the model names the right word first about 26% of the time, out of 3,015 choices, and has it in the top ten 59% of the time.
- Two dictionaries beat either one, clearly. Against Webster alone the chosen variant gains 330 words and loses 103. Against Wiktionary alone it gains 254 and loses 177 (p = 0.0002). This is the multiple-dictionaries idea working on meaning.
- The extras do not move the top answer. Against the two plain dictionaries the chosen variant gains 144 and loses 156 (p = 0.53). Stemming, related words and the hop push more right answers into the top 10 and top 100, and that is all.
- The dev split picked the hop variant by one word in 744. Any of the four middle rows is as good a headline. Call it 26%.

Examples from the test split:

| query | truth | model's top five |
| --- | --- | --- |
| a game played with rackets by two or four players who hit a ball back and forth over a net | tennis | tennis, double, pool, block, football |
| an artistic form of auditory communication incorporating instrumental or vocal tones | music | music, instrumental, ear, hammer, noise |
| distinctive manner of oral expression | accent | tongue, tradition, accent, speech, spoken |
| the act of consuming liquids | drinking | eating, thirsty, fuel, drinking, burning |
| in or of a state of physical or nervous tension | tense | tension, fear, health, trouble, care |
| sloping land (especially the slope beside a body of water) | bank | hill, bench, clay, mud, pitch |

The misses are reasonable. `tension` for `tense` is the right idea in the wrong part of speech. `hill` for a slope beside water is close. The model matches words. It does not know that "consuming liquids" is drinking and not eating unless some entry for `drinking` says "liquid".

## Limits

- This is word overlap between dictionaries. Three dictionaries describing the same word tend to reuse words, and that is what is being measured. A paraphrase that shares no words with any entry scores zero.
- The query is the first WordNet sense, which is not always the common one. For `run` it is a baseball score.
- Part of speech is ignored. Wiktionary's parts of speech are loaded and unused here.
- One hop through the query words' own entries did not help. A better use of the dictionary as a graph is the open question.

## What would raise it

1. Use part of speech: a definition that starts "the act of" wants a noun.
2. Weight the head of the definition. In "a game played with rackets", "game" says what kind of thing it is and the rest says which one.
3. The count-based word neighbours from `docs/ORDER_V3.md`, so "consuming" can reach "drink" without sharing a word.

## Running it

```bash
python3 scripts/fetch_refs.py
python3 -m pslm.bench.define_v1 [--append]
```

About 30 seconds.
