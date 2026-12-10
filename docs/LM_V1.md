# Next-word model and text generation, v1

This is the first thing in the repository that writes text. It also gives text a score that needs no judge.

## The model

`pslm/lm/ngram.py`. One table: how often each word followed each history of up to three words. The estimate blends long and short histories (Witten-Bell back-off). A history seen often, always followed by the same few words, trusts its own counts. A history seen once leans on the shorter one. One setting, `caution`, makes the model slower to trust a long history. There is no network.

From the one table:

- `bits(words)`: how surprised the model is by a text.
- `sample(...)`: text, one word at a time.
- `explain(words)`: for each word, its surprise and how long a history was actually found in training.

## The score

Bits per word: the model's average surprise at the next word, counting the end of a clause as a word. Lower is better. Perplexity is 2 to that power: the number of equally likely words the model is in effect choosing between. It is the size the text would compress to under the model, so nobody has to judge whether the output "sounds right".

Training text: 1.68 million clauses from the reference sources (definitions, usage examples, idioms), 124,000 distinct words. Words seen once become `<unk>`.

Two held-out sets, both kept out of training, along with anything that contains them:

- examples: 2,595 clauses from about 3% of Wiktionary's usage examples. Ordinary sentences.
- definitions: the 1,423 held-out phrases of the word-order test. Dictionary style.

A further 3% of the usage examples is the dev split, used to choose the history length and `caution`.

## Result

Commit `9cf71ff`, 2026-12-09. Log: `benchmarks/lm_v1_results.jsonl`. Runner: `python3 -m pslm.bench.lm_v1`.

| model | ordinary sentences: bits per word | perplexity | definitions: bits per word | perplexity |
| --- | ---: | ---: | ---: | ---: |
| no history (word frequency only) | 10.51 | 1,459 | 9.08 | 543 |
| one word of history | 9.05 | 529 | 7.67 | 204 |
| two words | 8.99 | 510 | 7.41 | 170 |
| three words | 9.15 | 568 | 7.64 | 200 |
| two words, caution 4 | 8.71 | 420 | 7.25 | 152 |
| three words, caution 4 (chosen on dev) | 8.68 | 409 | 7.25 | 152 |

- History helps: from 1,459 equally likely words down to 409 on ordinary sentences, and from 543 to 152 on definitions.
- More history made it worse until caution was added. Plain three-word history scores 568, worse than one word. With caution 4 it scores 409. This is the same lesson as the prior strength of 64 in the word-order model: a pattern seen once or twice should not outvote a shorter one seen thousands of times.
- It is much better at definitions than at ordinary sentences, 152 against 409, because nearly all of its text is definitions.

For scale, as far as I know: published count-based models of this kind, trained on about a million words of newspaper text and tested on newspaper text, reach a perplexity near 140, and good neural models reach under 60. Those numbers are for different text and are not comparable with these. They are here so that 409 is not mistaken for a strong result.

## What it writes

Ten samples from the chosen model, seed 20261209, nothing picked by hand:

- any oxyanion of ytterbium
- any of two or more separate software development effort based upon a shared history a common language for data definition and data manipulation
- one who supports the ideas and policies of the irish
- cause that of which the head of the club in all religious duties
- the application of fire in a kiln
- coarse south american herb with pungent scaly or toothed roots
- a cavity formed by placing a packet of data exchanged between two application programs across a network
- genera monotropa and sarcodes
- we with the best of a set of points to the feelings of others
- a design or image depicted on a shield

It writes dictionary definitions, because that is what it has read. Short ones are well formed. Long ones stay grammatical for a few words at a time and drift in meaning: "a cavity formed by placing a packet of data".

Of 200 samples, 42% are a training clause copied whole. With one word of history the figure is about 9%, and the text is much less coherent. More history buys fluency by remembering more, which is the trade every model of this kind makes. A test of generation has to report both numbers.

## What would make it better

In the order the measurements suggest:

1. Text that is not definitions. The gap between 152 and 409 is the training text, not the method.
2. The induced word classes (`docs/GRAMMAR_V1.md`) as a back-off level, as in the word-order model, so an unseen word sequence can lean on its class sequence.
3. A better blending rule (Kneser-Ney is the standard one, and still only counting).

## Limits

- Words seen once are folded into `<unk>`, which flatters the score slightly: 1.9% of the words in the ordinary sentences and 0.2% in the definitions.
- It models clauses, not sentences or paragraphs. Punctuation is removed and each clause starts fresh.
- Nothing here checks meaning. A fluent false definition scores as well as a true one.
