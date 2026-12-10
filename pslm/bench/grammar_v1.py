"""Grade grammar found by induction against a treebank people annotated.

    python3 scripts/fetch_refs.py                    # once
    python3 -m pslm.bench.grammar_v1 [--append]      # appends to benchmarks/grammar_v1_results.jsonl

Nothing here is told what a noun or a phrase is. The follow-table is counted
from the reference text (the same clauses the next-word model trains on). Two
things are induced from it and graded on the English Web Treebank of Universal
Dependencies (CC BY-SA 4.0; downloaded and sha256-checked, not stored in git).

1. Parts of speech. Words are clustered by the contexts they occur in
   (order_v5). Each cluster is then given the tag most of its words carry in
   the treebank's dev half, and scored on the test half: the share of words
   whose cluster's tag is their true tag. This is called many-to-one accuracy.
   It needs the dev tags only to name the clusters, not to form them.

2. Phrases. A sentence is cut at its weakest join, then each half again
   (pslm/grammar/induce.py). The brackets are compared with the spans each
   word and its dependents cover in the treebank. Sentences of 3 to 10 words.

The variant (word joins, class joins, or both; how many classes) is chosen on
the dev half and reported on the test half.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pslm.bench.g2p_v3 import wilson
from pslm.bench.lm_v1 import gather
from pslm.bench.order_v5 import RARE, induce_classes
from pslm.grammar import bracket, gold_spans, left_branching, read_conllu, right_branching, spans_of
from pslm.order.table import BigramTable
from pslm.refs import References

UD = {
    "dev": ("https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master/en_ewt-ud-dev.conllu",
            "ebd876f58675824910a380e1c28145739856a0d595fc44851d577d0e7047f356"),
    "test": ("https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master/en_ewt-ud-test.conllu",
             "5b5df91ca23677345b941dc58d81617753e0d2d8bee12094e2a25cead3c18973"),
}
CLASS_COUNTS = (50, 100, 200)
MIN_WORDS, MAX_WORDS = 3, 10


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def treebank(part: str, folder: Path | None = None):
    folder = folder or repo_root() / "data" / "refs" / "cache" / "ud"
    url, digest = UD[part]
    path = folder / url.rsplit("/", 1)[1]
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as response:  # noqa: S310 - pinned by sha256
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{path} does not match the pinned sha256")
    return read_conllu(path)


# ---- parts of speech ---------------------------------------------------------

def tag_accuracy(classes: dict[str, str], dev, test) -> dict:
    """Name each class by its commonest dev tag; score test words whose class tag is their tag."""
    by_class: dict[str, Counter] = {}
    for sentence in dev:
        for word, tag, _h in sentence:
            by_class.setdefault(classes.get(word, RARE), Counter())[tag] += 1
    overall = Counter(tag for s in dev for _w, tag, _h in s).most_common(1)[0][0]
    name = {c: counts.most_common(1)[0][0] for c, counts in by_class.items()}
    total = correct = 0
    for sentence in test:
        for word, tag, _h in sentence:
            total += 1
            correct += name.get(classes.get(word, RARE), overall) == tag
    low, high = wilson(correct, total)
    return {"accuracy": correct / total, "accuracy_ci95": [low, high], "correct": correct, "words": total,
            "classes_used": len(by_class)}


def shuffled(classes: dict[str, str], seed: int = 0) -> dict[str, str]:
    """The same class sizes with the clustered words dealt out at random. Own-class words are kept."""
    words = sorted(w for w, c in classes.items() if c.startswith("c") and c[1:].isdigit())
    labels = [classes[w] for w in words]
    random.Random(seed).shuffle(labels)
    out = dict(classes)
    out.update(zip(words, labels))
    return out


# ---- phrases -----------------------------------------------------------------

class Joins:
    """Strength of the join between neighbours, from word counts, class counts, or both."""

    def __init__(self, table: BigramTable, classes: dict[str, str] | None):
        self.table = table
        self.classes = classes
        if classes is not None:
            self.pair: Counter = Counter()
            self.first: Counter = Counter()
            self.second: Counter = Counter()
            for (a, b), n in table.pair.items():
                ca, cb = classes.get(a, RARE), classes.get(b, RARE)
                self.pair[(ca, cb)] += n
                self.first[ca] += n
                self.second[cb] += n
            self.total = sum(self.second.values())
            self.kinds = len(self.second) + 1

    def word(self, a: str, b: str) -> float:
        return math.log2(self.table.prob(a, b) / self.table.share(b))

    def klass(self, a: str, b: str) -> float:
        ca, cb = self.classes.get(a, RARE), self.classes.get(b, RARE)
        given = (self.pair.get((ca, cb), 0) + 0.5) / (self.first.get(ca, 0) + 0.5 * self.kinds)
        alone = (self.second.get(cb, 0) + 1.0) / (self.total + self.kinds)
        return math.log2(given / alone)


def bracket_scores(sentences, tree_for) -> dict:
    match = predicted = wanted = 0
    for sentence in sentences:
        gold = gold_spans(sentence)
        got = spans_of(tree_for(sentence))
        match += len(gold & got)
        predicted += len(got)
        wanted += len(gold)
    precision = match / predicted if predicted else 0.0
    recall = match / wanted if wanted else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"f1": f1, "precision": precision, "recall": recall, "sentences": len(sentences),
            "gold_spans": wanted, "predicted_spans": predicted, "matched": match}


def random_tree(n: int, rng):
    def build(lo, hi):
        if hi - lo == 1:
            return lo
        cut = rng.randrange(lo + 1, hi)
        return [build(lo, cut), build(cut, hi)]
    return build(0, n)


def sized(sentences):
    return [s for s in sentences if MIN_WORDS <= len(s) <= MAX_WORDS]


def run(log=print) -> dict:
    refs = References()
    train = gather(refs)[0]
    if refs.missing:
        raise SystemExit(f"missing reference files {refs.missing}; run scripts/fetch_refs.py first")
    table = BigramTable.from_phrases(train)
    del train
    dev, test = treebank("dev"), treebank("test")
    dev_short, test_short = sized(dev), sized(test)
    seen = sum(1 for s in test for w, _t, _h in s if w in table.unigram) / sum(len(s) for s in test)
    log(f"table entries {table.entries()}; treebank dev {len(dev)} test {len(test)} sentences; "
        f"{len(test_short)} test sentences of {MIN_WORDS}-{MAX_WORDS} words; {seen:.3f} of test words seen in the text")

    # parts of speech
    tags = []
    class_sets = {}
    for k in CLASS_COUNTS:
        classes = induce_classes(table, k)
        class_sets[k] = classes
        row = {"method": f"induced, {k} classes", "classes": k, **tag_accuracy(classes, dev, test),
               "dev_accuracy": tag_accuracy(classes, dev, dev)["accuracy"]}
        tags.append(row)
        scrambled = tag_accuracy(shuffled(classes), dev, test)
        tags.append({"method": f"same sizes, words dealt at random, {k} classes", "classes": k, **scrambled})
        log(f"tags {k} classes: {row['accuracy']:.3f}  (random deal {scrambled['accuracy']:.3f})")
    commonest = Counter(tag for s in dev for _w, tag, _h in s).most_common(1)[0][0]
    words = sum(len(s) for s in test)
    hits = sum(tag == commonest for s in test for _w, tag, _h in s)
    tags.append({"method": f"every word tagged {commonest}", "accuracy": hits / words, "correct": hits, "words": words})
    lexicon: dict[str, Counter] = {}
    for s in dev:
        for w, tag, _h in s:
            lexicon.setdefault(w, Counter())[tag] += 1
    hits = sum(lexicon[w].most_common(1)[0][0] == tag if w in lexicon else commonest == tag for s in test for w, tag, _h in s)
    tags.append({"method": "each word's commonest tag, learned from the tagged dev half (supervised reference)",
                 "accuracy": hits / words, "correct": hits, "words": words})
    best_tags = max((r for r in tags if r["method"].startswith("induced")), key=lambda r: r["dev_accuracy"])
    for row in tags:
        row["chosen_on_dev"] = row is best_tags

    # phrases
    trees = []
    variants = {"word joins": lambda j: (lambda a, b: j.word(a, b))}
    for k in CLASS_COUNTS:
        variants[f"class joins, {k} classes"] = (lambda j: (lambda a, b: j.klass(a, b)))
        variants[f"word + class joins, {k} classes"] = (lambda j: (lambda a, b: j.word(a, b) + j.klass(a, b)))
    for name, make in variants.items():
        k = next((k for k in CLASS_COUNTS if f" {k} classes" in name), None)
        joins = Joins(table, class_sets[k] if k else None)
        strength = make(joins)

        def tree_for(sentence, strength=strength):
            ws = [w for w, _t, _h in sentence]
            return bracket(len(ws), lambda i: strength(ws[i], ws[i + 1]))

        row = {"method": name, "induced": True, **bracket_scores(test_short, tree_for),
               "dev_f1": bracket_scores(dev_short, tree_for)["f1"]}
        trees.append(row)
        log(f"brackets {name}: dev {row['dev_f1']:.3f} test {row['f1']:.3f}")
    trees.append({"method": "right-branching", "induced": False,
                  **bracket_scores(test_short, lambda s: right_branching(len(s)))})
    trees.append({"method": "left-branching", "induced": False,
                  **bracket_scores(test_short, lambda s: left_branching(len(s)))})
    rng = random.Random(0)
    runs = [bracket_scores(test_short, lambda s: random_tree(len(s), rng)) for _ in range(5)]
    trees.append({"method": "random trees (mean of 5)", "induced": False,
                  **{key: sum(r[key] for r in runs) / 5 for key in ("f1", "precision", "recall")},
                  "sentences": len(test_short)})
    best_tree = max((r for r in trees if r["induced"]), key=lambda r: r["dev_f1"])
    for row in trees:
        row["chosen_on_dev"] = row is best_tree
        log(f"brackets {row['method']}: {row['f1']:.3f}")
    return {"tags": tags, "brackets": trees, "table_entries": table.entries(), "test_words_seen_in_text": seen,
            "treebank": {part: UD[part][1] for part in UD}}


def render(report: dict) -> str:
    lines = ["| parts of speech | accuracy |", "| --- | ---: |"]
    for r in report["tags"]:
        lines.append(f"| {r['method']}{' (chosen)' if r.get('chosen_on_dev') else ''} | {r['accuracy']:.3f} |")
    lines += ["", "| brackets | F1 | precision | recall |", "| --- | ---: | ---: | ---: |"]
    for r in report["brackets"]:
        lines.append(f"| {r['method']}{' (chosen)' if r.get('chosen_on_dev') else ''} | {r['f1']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)
    report = run()
    print(render(report))
    if args.append:
        root = repo_root()
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = "unknown"
        report.update({"commit": commit, "bench": "grammar_v1", "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        with (root / "benchmarks" / "grammar_v1_results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
