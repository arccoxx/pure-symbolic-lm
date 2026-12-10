"""Word classes found by induction: does grouping words by how they are used improve word order?

    python3 -m pslm.bench.order_v5 [--append]     # appends to benchmarks/order_v5_results.jsonl

Nothing about the classes is written by hand. Each word is the vector of what
precedes and follows it in the training text (as in order_v4). The vectors are
clustered (spherical k-means, fixed seed). The 150 most frequent words keep a
class of their own, because words like "the" and "of" each behave uniquely.

A class model then counts three-class patterns:

    P_class(c | a, b) = P(class of c | class of a, class of b) * P(c | its class)

and the three-word mixture of order_v3 backs off to a blend of that and the
two-word table:

    lower  = (1 - mix) * P_two_word(c | b) + mix * P_class(c | a, b)
    P      = ( count(a, b, c) + strength * lower ) / ( count(a, b) + strength )

The number of classes and ``mix`` are chosen on the development split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from scipy import sparse

from pslm.bench.order_v1 import load, repo_root, score
from pslm.bench.order_v2 import CONDITIONS, LeakFilter, SynonymTable, is_dev, paired, source_clauses
from pslm.bench.order_v3 import answers3, build
from pslm.bench.order_v4 import STRENGTH, WEIGHT, context_vectors, neighbours
from pslm.order.table import END, START
from pslm.order.trigram import TrigramModel
from pslm.refs import References

OWN_CLASS = 150
RARE = "<rare>"
GRID = [(k, mix) for k in (100, 400) for mix in (0.3, 0.6)]
ITERATIONS = 12


def induce_classes(table, k: int, seed: int = 0) -> dict[str, str]:
    """word -> class name. Frequent words are their own class; the rest are clustered by context."""
    rows, index, unit = context_vectors(table)
    freq = {w: table.first.get(w, 0) + table.unigram.get(w, 0) for w in rows}
    own = set(sorted(rows, key=lambda w: (-freq[w], w))[:OWN_CLASS])
    members = [w for w in rows if w not in own]
    matrix = unit[[index[w] for w in members]]
    rng = np.random.default_rng(seed)
    centres = matrix[np.sort(rng.choice(len(members), size=k, replace=False))].toarray()
    labels = np.zeros(len(members), dtype=np.int64)
    for _ in range(ITERATIONS):
        labels = np.asarray((matrix @ centres.T).argmax(axis=1)).ravel()
        onehot = sparse.csr_matrix((np.ones(len(members)), (labels, np.arange(len(members)))), shape=(k, len(members)))
        sums = np.asarray((onehot @ matrix).todense())
        norms = np.linalg.norm(sums, axis=1, keepdims=True)
        empty = norms.ravel() == 0
        norms[empty] = 1.0
        new = sums / norms
        new[empty] = centres[empty]
        centres = new
    classes = {w: w for w in own}
    classes.update({w: f"c{int(label)}" for w, label in zip(members, labels)})
    classes[START], classes[END] = START, END
    return classes


class ClassModel:
    def __init__(self, classes: dict[str, str], table):
        self.classes = classes
        self.table = table
        self.c3: Counter = Counter()
        self.c2ctx: Counter = Counter()
        self.c2: Counter = Counter()
        self.c1: Counter = Counter()
        self.size: Counter = Counter()
        self.members: Counter = Counter()
        for word, count in table.unigram.items():
            name = classes.get(word, RARE)
            self.size[name] += count
            self.members[name] += 1
        self.kinds = len(self.size) + 1

    def of(self, word: str) -> str:
        return self.classes.get(word, RARE)

    def add(self, words) -> None:
        chain = [START] + [self.of(w) for w in words] + [END]
        for a, b in zip(chain, chain[1:]):
            self.c2[(a, b)] += 1
            self.c1[a] += 1
        for a, b, c in zip(chain, chain[1:], chain[2:]):
            self.c3[(a, b, c)] += 1
            self.c2ctx[(a, b)] += 1

    def prob(self, a: str, b: str, c: str) -> float:
        ca, cb, cc = self.of(a), self.of(b), self.of(c)
        pair = (self.c2.get((cb, cc), 0) + 1.0 / self.kinds) / (self.c1.get(cb, 0) + 1.0)
        klass = (self.c3.get((ca, cb, cc), 0) + pair) / (self.c2ctx.get((ca, cb), 0) + 1.0)
        emit = (self.table.unigram.get(c, 0) + 1.0) / (self.size.get(cc, 0) + self.members.get(cc, 0) + 1.0)
        return klass * min(1.0, emit)


class ClassMixModel(TrigramModel):
    """order_v3's mixture, backing off to a blend of the two-word table and the class model."""

    def __init__(self, base: TrigramModel, class_model: ClassModel, mix: float):
        super().__init__(base.bigram, base.strength)
        self.triple, self.context = base.triple, base.context
        self.class_model = class_model
        self.mix = mix

    def prob(self, a: str, b: str, c: str) -> float:
        lower = (1.0 - self.mix) * self.bigram.prob(b, c) + self.mix * self.class_model.prob(a, b, c)
        seen = self.context.get((a, b), 0)
        if not seen:
            return lower
        return (self.triple.get((a, b, c), 0) + self.strength * lower) / (seen + self.strength)


def related(table, vocabulary):
    near = neighbours(table, vocabulary)
    moby = References(only=("moby",))
    return SynonymTable.wrap(
        table, WEIGHT, lambda word: list(dict.fromkeys(list(near.get(word, [])) + list(moby.synonyms(word)))))


def class_model_for(table, classes, base, extra, protected) -> ClassModel:
    model = ClassModel(classes, table)
    leak = LeakFilter(protected)
    for words in base:
        model.add(words)
    for words in extra:
        if leak.ok(words):
            model.add(words)
    return model


def run(log=print) -> list[dict]:
    refs = References()
    train_rows, held = load("train"), load("heldout")
    extra = [words for pair in CONDITIONS[-1][1] for words in source_clauses(refs, *pair)]
    if refs.missing:
        raise SystemExit(f"missing reference files {refs.missing}; run scripts/fetch_refs.py first")
    base = [row["phrase"].split() for row in train_rows]
    held_words = [row["phrase"].split() for row in held]
    markers = {START, END}

    dev = [row for row in train_rows if is_dev(row["phrase"])]
    dev_words = [row["phrase"].split() for row in dev]
    rest = [row["phrase"].split() for row in train_rows if not is_dev(row["phrase"])]
    dev_vocab = {w for p in dev_words for w in p}
    dev_table, dev_tri = build(rest, extra, held_words + dev_words, dev_vocab | markers)
    dev_tri.strength = STRENGTH
    dev_tri.bigram = related(dev_table, dev_vocab)
    plain_dev = score(dev, answers3(dev_tri, dev))["exact"]
    grid, cache = [], {}
    for k, mix in GRID:
        if k not in cache:
            cache[k] = class_model_for(dev_table, induce_classes(dev_table, k), rest, extra, held_words + dev_words)
        exact = score(dev, answers3(ClassMixModel(dev_tri, cache[k], mix), dev))["exact"]
        grid.append({"classes": k, "dev_exact": exact, "mix": mix})
        log(f"dev classes {k} mix {mix}: {exact:.4f} (without classes {plain_dev:.4f})")
    best = max(grid, key=lambda g: (g["dev_exact"], -g["classes"], -g["mix"]))
    del dev_table, dev_tri, cache

    held_vocab = {w for p in held_words for w in p}
    table, trigram = build(base, extra, held_words, held_vocab | markers)
    trigram.strength = STRENGTH
    trigram.bigram = related(table, held_vocab)
    before = answers3(trigram, held)
    classes = induce_classes(table, best["classes"])
    class_model = class_model_for(table, classes, base, extra, held_words)
    after = answers3(ClassMixModel(trigram, class_model, best["mix"]), held)

    sample = {}
    for name in sorted({c for c in classes.values() if c.startswith("c")}, key=lambda n: -class_model.size[n])[:6]:
        words = [w for w, c in classes.items() if c == name]
        sample[name] = sorted(words, key=lambda w: (-table.unigram.get(w, 0), w))[:10]

    reports = []
    first = score(held, before)
    first.update({"condition": "three-word mixture + related words (best of round four)", "classes": None, "mix": None})
    reports.append(first)
    second = score(held, after)
    second.update({"condition": "the same + induced word classes", "classes": best["classes"], "mix": best["mix"],
                   "paired_against_without_classes": paired(held, before, after),
                   "dev": {"grid": grid, "dev_phrases": len(dev), "dev_without_classes": plain_dev},
                   "own_class_words": OWN_CLASS, "clustered_words": sum(c.startswith("c") for c in classes.values()),
                   "class_examples": sample, "class_triples": len(class_model.c3)})
    reports.append(second)
    for report in reports:
        log(f"held-out {report['condition']}: {report['exact']:.3f}")
    return reports


def render(reports: list[dict]) -> str:
    lines = ["| model | exact | 95% interval | neighbours kept | 3 words | 5 words | 8 words |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for r in reports:
        low, high = r["exact_ci95"]
        by = r["by_words"]
        lines.append(f"| {r['condition']} | {r['exact']:.3f} | {low:.3f} to {high:.3f} | {r['pairs']:.3f} | "
                     f"{by['3']['exact']:.3f} | {by['5']['exact']:.3f} | {by['8']['exact']:.3f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)
    reports = run()
    print(render(reports))
    print(json.dumps(reports[-1].get("class_examples"), indent=1))
    if args.append:
        root = repo_root()
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = "unknown"
        stamp = {"commit": commit, "bench": "order_v5",
                 "heldout_sha256": hashlib.sha256((root / "data/order/order_v1_heldout.jsonl").read_bytes()).hexdigest(),
                 "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with (root / "benchmarks" / "order_v5_results.jsonl").open("a", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps({**report, **stamp}, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
