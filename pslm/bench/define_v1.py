"""Definition to word: read a definition the model has not seen and name the word.

    python3 scripts/fetch_refs.py                 # once
    python3 -m pslm.bench.define_v1 [--append]    # appends to benchmarks/define_v1_results.jsonl

The queries are Open English WordNet definitions (data/define/define_v1.jsonl).
The model never reads WordNet. What it knows about each of the 3,015 candidate
words is what other references say: Webster 1913, Wiktionary, and optionally
the related-word lists of Moby and Wiktionary. It ranks every candidate for
each query. Chance is 1 in 3,015.

Every method is counting. A candidate is the bag of words in its definitions.
A query is scored against each bag with BM25, a standard word-overlap score
that weights rare words more and long entries less.

Variants, chosen on the dev split:

- which dictionaries the bag is built from (one, the other, or both);
- stem: fold simple endings (-s, -ed, -ing, -ly) so "consuming" meets "consume";
- related: add each candidate's related words to its bag;
- hop: also let each query word stand for the words in its own definitions,
  so a query can reach a candidate through a word that neither of them uses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import sparse

from pslm.bench.g2p_v3 import wilson
from pslm.order.table import tokenize
from pslm.refs import References

K1, B = 1.5, 0.75                      # the usual BM25 constants; not tuned
RELATED = ("moby", "wiktionary_en")
VARIANTS = [
    {"name": "webster only", "dicts": ("webster1913",), "stem": False, "related": 0.0, "hop": 0.0},
    {"name": "wiktionary only", "dicts": ("wiktionary_en",), "stem": False, "related": 0.0, "hop": 0.0},
    {"name": "both dictionaries", "dicts": ("webster1913", "wiktionary_en"), "stem": False, "related": 0.0, "hop": 0.0},
    {"name": "both + stem", "dicts": ("webster1913", "wiktionary_en"), "stem": True, "related": 0.0, "hop": 0.0},
    {"name": "both + stem + related words", "dicts": ("webster1913", "wiktionary_en"), "stem": True, "related": 1.0, "hop": 0.0},
    {"name": "both + stem + related words x3", "dicts": ("webster1913", "wiktionary_en"), "stem": True, "related": 3.0, "hop": 0.0},
    {"name": "both + stem + related words + hop 0.2", "dicts": ("webster1913", "wiktionary_en"), "stem": True, "related": 1.0, "hop": 0.2},
    {"name": "both + stem + related words + hop 0.5", "dicts": ("webster1913", "wiktionary_en"), "stem": True, "related": 1.0, "hop": 0.5},
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def stem(word: str) -> str:
    """Fold a few endings. Crude on purpose: one rule list, no exceptions table."""
    for ending, keep in (("ies", "y"), ("ing", ""), ("ed", ""), ("ly", ""), ("es", ""), ("s", "")):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: len(word) - len(ending)] + keep
    return word


def terms(text: str, stemmed: bool) -> list[str]:
    words = tokenize(text)
    return [stem(w) for w in words] if stemmed else words


def load_rows() -> list[dict]:
    path = repo_root() / "data" / "define" / "define_v1.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class Ranker:
    """BM25 over one bag of words per candidate."""

    def __init__(self, words: list[str], bags: list[Counter]):
        self.words = words
        vocabulary = sorted({term for bag in bags for term in bag})
        self.column = {term: i for i, term in enumerate(vocabulary)}
        r, c, v = [], [], []
        for row, bag in enumerate(bags):
            for term, count in bag.items():
                r.append(row); c.append(self.column[term]); v.append(float(count))
        tf = sparse.csr_matrix((v, (r, c)), shape=(len(bags), len(vocabulary)))
        length = np.asarray(tf.sum(axis=1)).ravel()
        mean = float(length.mean()) or 1.0
        seen = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1.0 + (len(bags) - seen + 0.5) / (seen + 0.5))
        coo = tf.tocoo()
        norm = K1 * (1.0 - B + B * length[coo.row] / mean)
        weight = coo.data * (K1 + 1.0) / (coo.data + norm) * self.idf[coo.col]
        self.matrix = sparse.csr_matrix((weight, (coo.row, coo.col)), shape=tf.shape).T.tocsr()   # term x candidate

    def query_vector(self, counts: dict[str, float]) -> sparse.csr_matrix:
        cols = [self.column[t] for t in counts if t in self.column]
        vals = [counts[t] for t in counts if t in self.column]
        return sparse.csr_matrix((vals, ([0] * len(cols), cols)), shape=(1, len(self.column)))

    def scores(self, counts: dict[str, float]) -> np.ndarray:
        return np.asarray((self.query_vector(counts) @ self.matrix).todense()).ravel()


def build(rows: list[dict], variant: dict, refs: References):
    """Return ``score(query_text) -> array of one score per candidate``."""
    words = [row["word"] for row in rows]
    stemmed = variant["stem"]
    bags = []
    for word in words:
        bag: Counter = Counter()
        for name in variant["dicts"]:
            for definition in refs.definitions(word).get(name, []):
                bag.update(terms(definition, stemmed))
        if variant["related"]:
            related_refs = build.related
            for other in related_refs.synonyms(word):
                for token in terms(other, stemmed):
                    bag[token] += variant["related"]
        bags.append(bag)
    ranker = Ranker(words, bags)
    position = {stem(w) if stemmed else w: i for i, w in enumerate(words)}
    hop = variant["hop"]

    def score(query: str) -> np.ndarray:
        counts = Counter(terms(query, stemmed))
        total = ranker.scores(counts)
        if hop:
            for term, count in counts.items():
                row = position.get(term)
                if row is None:
                    continue
                # The query word is itself a candidate: let the words of its own entry speak for it,
                # weighted down, and less for a word that is common across entries.
                bag = bags[row]
                size = sum(bag.values()) or 1.0
                spread = {t: hop * count * n / size for t, n in bag.items()}
                total = total + ranker.scores(spread)
        return total

    return score, ranker


def evaluate(rows: list[dict], subset: list[int], score) -> dict:
    ranks = []
    for i in subset:
        values = score(rows[i]["query"])
        own = values[i]
        # Worst rank among ties, so a method cannot gain by scoring everything equally.
        ranks.append(int(np.sum(values >= own)) if own > 0 else len(rows))
    n = len(ranks)
    top1 = sum(r == 1 for r in ranks)
    low, high = wilson(top1, n)
    return {"n": n, "top1": top1 / n, "top1_correct": top1, "top1_ci95": [low, high],
            "top10": sum(r <= 10 for r in ranks) / n, "top100": sum(r <= 100 for r in ranks) / n,
            "mrr": sum(1.0 / r for r in ranks) / n, "median_rank": float(np.median(ranks)), "ranks": ranks}


def run(log=print) -> list[dict]:
    rows = load_rows()
    refs = References()
    build.related = References(only=RELATED)
    have = set(refs._load_defs())
    if not {"webster1913", "wiktionary_en"} <= have:
        raise SystemExit("missing dictionaries; run scripts/fetch_refs.py first")
    dev = [i for i, row in enumerate(rows) if row["split"] == "dev"]
    test = [i for i, row in enumerate(rows) if row["split"] == "test"]
    reports = []
    for variant in VARIANTS:
        score, ranker = build(rows, variant, refs)
        on_dev = evaluate(rows, dev, score)
        on_test = evaluate(rows, test, score)
        ranks = on_test.pop("ranks")
        on_dev.pop("ranks")
        report = {**on_test, "variant": variant["name"], "settings": {k: v for k, v in variant.items() if k != "name"},
                  "dev_top1": on_dev["top1"], "dev_mrr": on_dev["mrr"], "dev_n": on_dev["n"],
                  "candidates": len(rows), "chance_top1": 1.0 / len(rows), "vocabulary": len(ranker.column),
                  "_ranks": ranks}
        reports.append(report)
        log(f"{variant['name']}: dev top-1 {on_dev['top1']:.3f}  test top-1 {on_test['top1']:.3f}  top-10 {on_test['top10']:.3f}")
    best = max(reports, key=lambda r: (r["dev_top1"], r["dev_mrr"]))
    for report in reports:
        report["chosen_on_dev"] = report is best
    # Paired comparison of the chosen variant against one dictionary alone and against both without extras.
    for name in ("webster only", "wiktionary only", "both dictionaries"):
        other = next(r for r in reports if r["variant"] == name)
        if other is best:
            continue
        gained = sum(a == 1 and b != 1 for a, b in zip(best["_ranks"], other["_ranks"]))
        lost = sum(a != 1 and b == 1 for a, b in zip(best["_ranks"], other["_ranks"]))
        n, k = gained + lost, min(gained, lost)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) if n else 1.0
        best.setdefault("paired_top1_against", {})[name] = {"gained": gained, "lost": lost, "p_value": min(1.0, 2 * tail)}
    for report in reports:
        report.pop("_ranks")
    return reports


def render(reports: list[dict]) -> str:
    lines = ["| what the model knows | dev top-1 | test top-1 | 95% interval | top-10 | top-100 | median rank |",
             "| --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for r in reports:
        low, high = r["top1_ci95"]
        mark = " (chosen)" if r["chosen_on_dev"] else ""
        lines.append(f"| {r['variant']}{mark} | {r['dev_top1']:.3f} | {r['top1']:.3f} | {low:.3f} to {high:.3f} | "
                     f"{r['top10']:.3f} | {r['top100']:.3f} | {r['median_rank']:.0f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)
    reports = run()
    print(render(reports))
    if args.append:
        root = repo_root()
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = "unknown"
        stamp = {"commit": commit, "bench": "define_v1",
                 "define_sha256": hashlib.sha256((root / "data/define/define_v1.jsonl").read_bytes()).hexdigest(),
                 "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with (root / "benchmarks" / "define_v1_results.jsonl").open("a", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps({**report, **stamp}, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
