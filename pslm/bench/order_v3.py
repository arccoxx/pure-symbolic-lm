"""Word order, round three: how high can a follow-table go, and does a Bayesian mixture get closer?

    python3 scripts/fetch_refs.py                 # once
    python3 -m pslm.bench.order_v3 [--append]     # appends to benchmarks/order_v3_results.jsonl

Same held-out set as order_v1 and order_v2. Same training text as the best
order_v2 condition (everything, with the leak rule). Two questions.

1. Ceilings. An oracle table is built from the same text plus the held-out
   phrases themselves. It has seen every answer, so its score is not a result.
   It is the most a model of that shape can reach on this test: if a two-word
   table that knows the answers still misses a phrase, no two-word table can
   get it.

2. A three-word model with Bayesian back-off (pslm/order/trigram.py). Its one
   setting, the prior strength, is chosen on the development split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone

from pslm.bench.order_v1 import load, repo_root, score
from pslm.bench.order_v2 import CONDITIONS, LeakFilter, SynonymTable, answers, is_dev, paired, source_clauses
from pslm.order.table import END, START, BigramTable
from pslm.order.trigram import TrigramModel, unscramble3
from pslm.refs import References

EVERYTHING = CONDITIONS[-1][1]
THESAURUS = {"weight": 8.0, "thesauri": ("moby",), "min_sources": 1}   # chosen in order_v2 on the dev split
STRENGTHS = (0.25, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0)


def build(base, extra, protected, vocabulary, unfiltered=()):
    """Two-word table plus three-word counts over ``vocabulary``. ``unfiltered`` skips the leak rule."""
    leak = LeakFilter(protected)
    table = BigramTable.from_phrases(base)
    trigram = TrigramModel(table)
    for words in base:
        trigram.add(words, vocabulary)

    def add(words):
        chain = [START] + words + [END]
        for left, right in zip(chain, chain[1:]):
            table.pair[(left, right)] += 1
            table.first[left] += 1
            table.unigram[right] += 1
            table.total += 1
        table.phrases += 1
        trigram.add(words, vocabulary)

    for words in extra:
        if leak.ok(words):
            add(words)
    for words in unfiltered:
        add(list(words))
    return table, trigram


def with_thesaurus(table):
    refs = References(only=THESAURUS["thesauri"])
    return SynonymTable.wrap(table, THESAURUS["weight"], lambda word: refs.synonyms(word, THESAURUS["min_sources"]))


def answers3(model, rows):
    return [unscramble3(model, row["phrase"].split()) for row in rows]


def run(log=print) -> list[dict]:
    refs = References()
    train_rows, held = load("train"), load("heldout")
    extra = [words for pair in EVERYTHING for words in source_clauses(refs, *pair)]
    if refs.missing:
        raise SystemExit(f"missing reference files {refs.missing}; run scripts/fetch_refs.py first")
    base = [row["phrase"].split() for row in train_rows]
    held_words = [row["phrase"].split() for row in held]
    markers = {START, END}

    # Prior strength, on the development split only.
    dev = [row for row in train_rows if is_dev(row["phrase"])]
    dev_words = [row["phrase"].split() for row in dev]
    rest = [row["phrase"].split() for row in train_rows if not is_dev(row["phrase"])]
    dev_table, dev_tri = build(rest, extra, held_words + dev_words, {w for p in dev_words for w in p} | markers)
    dev_tri.bigram = with_thesaurus(dev_table)
    dev_two = score(dev, answers(dev_tri.bigram, dev))["exact"]
    grid = []
    for strength in STRENGTHS:
        dev_tri.strength = strength
        dev_tri._cache.clear()
        exact = score(dev, answers3(dev_tri, dev))["exact"]
        grid.append({"dev_exact": exact, "strength": strength})
        log(f"dev strength {strength}: {exact:.4f} (two-word table with thesaurus {dev_two:.4f})")
    strength = max(grid, key=lambda g: (g["dev_exact"], g["strength"]))["strength"]
    del dev_table, dev_tri

    vocabulary = {w for p in held_words for w in p} | markers
    table, trigram = build(base, extra, held_words, vocabulary)
    trigram.strength = strength
    reports = []

    def record(name, given, kind, model_entries, compare=None, note=""):
        report = score(held, given)
        report.update({"condition": name, "kind": kind, "entries": model_entries, "note": note,
                       "prior_strength": strength if "three" in name else None})
        if compare is not None:
            report["paired_against_two_word_table_with_thesaurus"] = paired(held, compare, given)
        reports.append(report)
        log(f"{name}: {report['exact']:.3f}")
        return given

    two = record("two-word table + thesaurus", answers(with_thesaurus(table), held), "result", table.entries())
    record("three-word mixture", answers3(trigram, held), "result", table.entries() + trigram.entries(), two)
    trigram.bigram = with_thesaurus(table)
    trigram._cache.clear()
    record("three-word mixture + thesaurus", answers3(trigram, held), "result",
           table.entries() + trigram.entries(), two)
    reports[-1]["dev"] = {"grid": grid, "dev_phrases": len(dev), "dev_two_word_exact": dev_two}

    # Ceilings: the same text plus the held-out phrases, no leak rule. These models have seen the answers.
    o_table, o_tri = build(base, extra, [], vocabulary, unfiltered=held_words)
    o_tri.strength = strength
    note = "oracle: trained on the held-out phrases too; a ceiling for this model shape, not a result"
    record("ceiling: two-word table that has seen the answers", answers(o_table, held), "ceiling", o_table.entries(), note=note)
    record("ceiling: three-word mixture that has seen the answers", answers3(o_tri, held), "ceiling",
           o_table.entries() + o_tri.entries(), note=note)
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
    if args.append:
        root = repo_root()
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = "unknown"
        stamp = {"commit": commit, "bench": "order_v3",
                 "heldout_sha256": hashlib.sha256((root / "data/order/order_v1_heldout.jsonl").read_bytes()).hexdigest(),
                 "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with (root / "benchmarks" / "order_v3_results.jsonl").open("a", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps({**report, **stamp}, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
