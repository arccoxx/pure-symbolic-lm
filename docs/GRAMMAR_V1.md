# Grammar by induction, v1

The question: can the model find grammar in its own counts, with no rule written by hand, and how would we know?

"How would we know" needs an outside judge. The judge here is the English Web Treebank of Universal Dependencies: about 2,000 sentences in each of its dev and test halves, in which people marked every word's part of speech and which word it depends on. It is CC BY-SA 4.0. The benchmark downloads it, checks its sha256, and does not store it in git. Nothing in the treebank is used to form the grammar. It is only used to grade it.

Commit `e6d7d5c`, 2026-12-09. Log: `benchmarks/grammar_v1_results.jsonl`. Runner: `python3 -m pslm.bench.grammar_v1`.

The follow-table is counted from 1.68 million clauses of reference text (definitions, usage examples, idioms). 92.5% of the treebank's test words occur somewhere in that text.

## Part 1: parts of speech

Words are clustered by what comes before and after them (`docs/ORDER_V3.md`, round five). To grade the clusters, each one is given the tag most of its words carry in the dev half, and then scored on the test half: the share of words whose cluster's tag is their real tag. The tags name the clusters. They do not shape them.

| method | words tagged right, of 21,998 |
| --- | ---: |
| every word tagged NOUN | 18.7% |
| same cluster sizes, words dealt out at random | 63.1% |
| induced clusters, 200 (chosen on dev) | 74.8% |
| induced clusters, 100 | 74.9% |
| induced clusters, 50 | 72.5% |
| each word's commonest tag, looked up from the tagged dev half | 79.7% |

- The clusters recover most of what a word-by-word method can. The last row is a supervised reference: it reads the answers for every word in the dev half and still gets 79.7%, because many words take several tags ("run" is a noun and a verb). The induced clusters, which were never shown a tag, get 74.8%.
- The random deal scores 63.1%, not 19%, because the 150 most frequent words each keep their own cluster, and words like "the" and "of" are a large share of any text. The gain that clustering itself earns is the 11.7 points between 63.1% and 74.8%.

So the model did find parts of speech. It was not told they exist.

## Part 2: phrases

`pslm/grammar/induce.py`. The parser has no rules. For every pair of neighbours it has one number: how much more often they sit side by side than chance would have it. It cuts the sentence at its weakest join, then cuts each half the same way. What is left is a tree.

The brackets are compared with the span each word covers together with its dependents in the treebank. Test sentences of 3 to 10 words: 865 sentences, 1,189 gold spans.

| method | F1 | precision | recall |
| --- | ---: | ---: | ---: |
| left-branching (always group from the left) | 0.063 | 0.042 | 0.124 |
| random trees | 0.173 | 0.116 | 0.341 |
| induced, joins between words | 0.205 | 0.138 | 0.405 |
| induced, joins between word classes, 200 classes (chosen on dev) | 0.226 | 0.151 | 0.445 |
| induced, joins between word classes, 50 classes | 0.236 | 0.158 | 0.466 |
| right-branching (always group from the right) | 0.324 | 0.217 | 0.638 |

- The induced parser beats random trees, 0.226 against 0.173. There is real structure in the counts.
- Joins between classes beat joins between words. The induced parts of speech are doing work.
- It loses to right-branching, 0.226 against 0.324. Right-branching is not a parser. It is the single fact that English phrases tend to grow to the right, applied blindly. This has been the standard result for this family of methods since the 1990s: mutual information alone does not beat it.
- Precision is low for every method because a binary tree over n words always proposes n minus 2 spans, and the treebank has about 1.4 per sentence.

So phrase structure has not been found yet. What has been found is weaker: which neighbours cohere.

## What this does and does not show

- Found by induction, with an outside grade: parts of speech.
- Not found: phrase structure that beats a blind rightward guess.
- Not attempted: using either to improve generation. The class model already helps word order (`docs/ORDER_V3.md`). Nothing here feeds the text generator.

## What would get past right-branching

The methods that first did are known, and they are still counting methods:

1. Constituent-context model (Klein and Manning, 2002). It scores a span by the classes inside it and the classes just outside it, and fits by expectation-maximisation. It was the first to beat right-branching on short English sentences. The alignment in `pslm/baselines/aligned_backoff.py` already uses expectation-maximisation, so the machinery is not new to this repository.
2. Learn the branching direction from the data: measure whether joins are tighter on the left or the right of a class, and bias the cuts.
3. Use the direction of the dependency, not only the strength: "the" attaches to what follows it, "of" to what it follows.

## Limits

- Dependency spans are a stand-in for phrases. A verb's span is its whole clause, so verb phrases are never in the gold set.
- The text the counts come from is dictionary prose. The treebank is web text: blogs, emails, reviews.
- The treebank's sentences were lower-cased and had punctuation removed before grading.
