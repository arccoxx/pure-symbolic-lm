"""Score the next-word model on text it has not seen, and look at what it writes.

    python3 scripts/fetch_refs.py              # once
    python3 -m pslm.bench.lm_v1 [--append]     # appends to benchmarks/lm_v1_results.jsonl

Training text: every clause the reference sources offer (definitions, usage
examples, idioms) plus the order_v1 training phrases.

Two held-out sets, both kept out of training:

- examples: about 3% of Wiktionary's usage examples, chosen by hash. Ordinary sentences.
- definitions: the order_v1 held-out phrases. Dictionary style.

The score is bits per word: how surprised the model is, on average, by the
next word (the end of a clause counts as a word). Lower is better. Perplexity
is 2 to that power, the number of equally likely words the model is in effect
choosing between. No judge is needed: it is the size the text would compress to.

A training clause is dropped when it contains a held-out clause, or is a run
of four or more words inside one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from pslm.bench.order_v1 import load
from pslm.lm import UNK, WordModel
from pslm.refs import References, clauses, contains_any, sub_ngrams
from pslm.order.table import tokenize

SOURCES = [("webster1913", "dictionary"), ("oewn2024", "dictionary"), ("wiktionary_en", "dictionary"),
           ("oewn2024", "examples"), ("wiktionary_en", "examples"),
           ("magpie", "idioms"), ("wiktionary_en", "idioms"), ("repo_phrasebook", "phrasebook")]
ORDERS = (1, 2, 3, 4)
CAUTIONS = (1.0, 2.0, 4.0, 8.0)
SAMPLES = 200
SEED = 20261209


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def held_example(text: str) -> bool:
    return hashlib.sha256(("lm:" + text).encode("utf-8")).digest()[0] < 8


def dev_example(text: str) -> bool:
    """Another 3% of the usage examples, used only to choose the history length and caution."""
    return 8 <= hashlib.sha256(("lm:" + text).encode("utf-8")).digest()[0] < 16


def gather(refs: References):
    """Return ``(training clauses, held-out example clauses, held-out definition clauses)``."""
    held_examples, dev_examples, raw = [], [], []
    for name, kind in SOURCES:
        source = next(s for s in refs.available(kind) if s.name == name)
        for row in refs.rows(source, kind):
            if kind == "dictionary":
                for definition in row["defs"]:
                    raw.extend(clauses(definition))
            elif kind == "examples":
                pieces = clauses(row["p"])
                if name == "wiktionary_en" and held_example(row["p"]):
                    held_examples.extend(p for p in pieces if len(p) >= 3)
                elif name == "wiktionary_en" and dev_example(row["p"]):
                    dev_examples.extend(p for p in pieces if len(p) >= 3)
                else:
                    raw.extend(pieces)
            else:
                words = tokenize(row["p"])
                if len(words) >= 2:
                    raw.append(words)
    held_definitions = [row["phrase"].split() for row in load("heldout")]
    raw.extend(row["phrase"].split() for row in load("train"))
    protected = held_examples + dev_examples + held_definitions
    full = {tuple(words) for words in protected}
    inside = sub_ngrams(protected, 4)
    sizes = range(3, 41)
    train, dropped = [], 0
    for words in raw:
        if tuple(words) in inside or tuple(words) in full or contains_any(words, full, sizes):
            dropped += 1
            continue
        train.append([sys.intern(w) for w in words])
    return train, held_examples, held_definitions, dropped, dev_examples


def measure(model: WordModel, sentences) -> dict:
    bits = sum(model.bits(words) for words in sentences)
    words = sum(len(s) + 1 for s in sentences)
    unknown = sum(i == UNK for s in sentences for i in model.ids(s))
    per_word = bits / words
    return {"bits_per_word": per_word, "perplexity": 2.0 ** per_word, "clauses": len(sentences), "words": words,
            "unknown_word_rate": unknown / max(1, words - len(sentences))}


def generation(model: WordModel, train) -> dict:
    seen = {tuple(words) for words in train}
    rng = random.Random(SEED)
    texts = [model.sample(rng, (), max_words=30) for _ in range(SAMPLES)]
    copied = sum(tuple(t) in seen for t in texts)
    return {"samples": SAMPLES, "copied_whole_from_training": copied / SAMPLES,
            "mean_words": sum(len(t) for t in texts) / SAMPLES,
            "first_ten": [" ".join(t) for t in texts[:10]]}


def run(log=print) -> list[dict]:
    refs = References()
    train, held_examples, held_definitions, dropped, dev_examples = gather(refs)
    if refs.missing:
        raise SystemExit(f"missing reference files {refs.missing}; run scripts/fetch_refs.py first")
    log(f"training clauses {len(train)}, dropped {dropped}, held-out examples {len(held_examples)}, definitions {len(held_definitions)}")
    reports = []
    for order in ORDERS:
        model = WordModel(order)
        model.fit(train)
        for caution in (CAUTIONS if order > 1 else (1.0,)):
            model.caution = caution
            report = {"order": order, "caution": caution, "entries": model.entries(), "vocabulary": len(model.words),
                      "train_clauses": len(train), "train_words": model.tokens, "clauses_dropped_by_leak_rule": dropped,
                      "dev_bits_per_word": measure(model, dev_examples)["bits_per_word"], "dev_clauses": len(dev_examples),
                      "examples": measure(model, held_examples), "definitions": measure(model, held_definitions)}
            if order >= 2:
                report["generation"] = generation(model, train)
            report["peak_memory_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
            reports.append(report)
            log(f"order {order} caution {caution}: dev {report['dev_bits_per_word']:.3f}, examples "
                f"{report['examples']['bits_per_word']:.3f} bits/word, definitions {report['definitions']['bits_per_word']:.3f}")
        del model
    best = min(reports, key=lambda r: r["dev_bits_per_word"])
    for report in reports:
        report["chosen_on_dev"] = report is best
    return reports


def render(reports: list[dict]) -> str:
    lines = ["| words of history | caution | entries | dev bits/word | examples: bits/word | perplexity | definitions: bits/word | perplexity | samples copied whole |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in reports:
        copied = r.get("generation", {}).get("copied_whole_from_training")
        mark = " (chosen)" if r.get("chosen_on_dev") else ""
        lines.append(f"| {r['order'] - 1}{mark} | {r['caution']:g} | {r['entries']} | {r['dev_bits_per_word']:.3f} | {r['examples']['bits_per_word']:.2f} | {r['examples']['perplexity']:.0f} | "
                     f"{r['definitions']['bits_per_word']:.2f} | {r['definitions']['perplexity']:.0f} | "
                     f"{'' if copied is None else format(copied, '.2f')} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)
    reports = run()
    print(render(reports))
    for r in reports:
        if "generation" in r and r.get("chosen_on_dev"):
            print(f"\nhistory {r['order'] - 1}, caution {r['caution']:g}:")
            for text in r["generation"]["first_ten"]:
                print("  ", text)
    if args.append:
        root = repo_root()
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = "unknown"
        stamp = {"commit": commit, "bench": "lm_v1", "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with (root / "benchmarks" / "lm_v1_results.jsonl").open("a", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps({**report, **stamp}, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
