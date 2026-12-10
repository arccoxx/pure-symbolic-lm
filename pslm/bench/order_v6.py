"""Does adding English Wiktionary improve word order?

    python3 -m pslm.bench.order_v6 [--append]     # appends to benchmarks/order_v6_results.jsonl

The model and every setting are those of order_v5 (three-word Bayesian mixture,
prior strength 64, related words from Moby plus count-based neighbours, 100
induced classes, blend 0.6). Nothing is retuned. Only the training text changes:
the order_v5 text, or that text plus Wiktionary's definitions, usage examples
and idioms. The leak rule is applied to Wiktionary as to every other source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

from pslm.bench.order_v1 import load, repo_root, score
from pslm.bench.order_v2 import CONDITIONS, LeakFilter, paired, source_clauses
from pslm.bench.order_v3 import answers3, build
from pslm.bench.order_v4 import STRENGTH
from pslm.bench.order_v5 import ClassMixModel, class_model_for, induce_classes, related
from pslm.order.table import END, START
from pslm.refs import References

CLASSES, MIX = 100, 0.6           # chosen in order_v5 on the development split
WIKTIONARY = [("wiktionary_en", "dictionary"), ("wiktionary_en", "examples"), ("wiktionary_en", "idioms")]


def interned(refs, pairs):
    return [[sys.intern(w) for w in words] for pair in pairs for words in source_clauses(refs, *pair)]


def one(name, base, extra, held, log):
    held_words = [row["phrase"].split() for row in held]
    vocabulary = {w for p in held_words for w in p}
    table, trigram = build(base, extra, held_words, vocabulary | {START, END})
    trigram.strength = STRENGTH
    trigram.bigram = related(table, vocabulary)
    classes = induce_classes(table, CLASSES)
    model = ClassMixModel(trigram, class_model_for(table, classes, base, extra, held_words), MIX)
    given = answers3(model, held)
    leak = LeakFilter(held_words)
    dropped = sum(not leak.ok(words) for words in extra)
    report = score(held, given)
    report.update({"condition": name, "train_phrases": table.phrases, "table_entries": table.entries(),
                   "three_word_entries": trigram.entries(), "clauses_offered": len(extra),
                   "clauses_dropped_by_leak_rule": dropped, "classes": CLASSES, "mix": MIX,
                   "prior_strength": STRENGTH})
    log(f"{name}: {report['exact']:.3f}")
    return report, given


def run(log=print) -> list[dict]:
    refs = References()
    train_rows, held = load("train"), load("heldout")
    base = [row["phrase"].split() for row in train_rows]
    before_text = interned(refs, CONDITIONS[-1][1])
    if refs.missing:
        raise SystemExit(f"missing reference files {refs.missing}; run scripts/fetch_refs.py first")
    first, before = one("round-five text", base, before_text, held, log)
    more = interned(refs, WIKTIONARY)
    if refs.missing:
        raise SystemExit(f"missing reference files {refs.missing}; run scripts/fetch_refs.py first")
    second, after = one("round-five text + Wiktionary", base, before_text + more, held, log)
    second["paired_against_round_five_text"] = paired(held, before, after)
    return [first, second]


def render(reports: list[dict]) -> str:
    lines = ["| training text | phrases | exact | 95% interval | descriptions | webster | 3 words | 8 words |",
             "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for r in reports:
        low, high = r["exact_ci95"]
        lines.append(f"| {r['condition']} | {r['train_phrases']} | {r['exact']:.3f} | {low:.3f} to {high:.3f} | "
                     f"{r['by_source']['descriptions']['exact']:.3f} | {r['by_source']['webster']['exact']:.3f} | "
                     f"{r['by_words']['3']['exact']:.3f} | {r['by_words']['8']['exact']:.3f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)
    reports = run()
    print(render(reports))
    print(json.dumps(reports[-1]["paired_against_round_five_text"]))
    if args.append:
        root = repo_root()
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = "unknown"
        stamp = {"commit": commit, "bench": "order_v6",
                 "heldout_sha256": hashlib.sha256((root / "data/order/order_v1_heldout.jsonl").read_bytes()).hexdigest(),
                 "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with (root / "benchmarks" / "order_v6_results.jsonl").open("a", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps({**report, **stamp}, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
