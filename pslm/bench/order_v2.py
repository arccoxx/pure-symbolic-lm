"""Does more reference material improve word-order recovery?

    python3 scripts/fetch_refs.py                 # once; downloads the sources
    python3 -m pslm.bench.order_v2                # print the table
    python3 -m pslm.bench.order_v2 --append       # also append to benchmarks/order_v2_results.jsonl

The test is the frozen held-out set of order_v1 (1,423 phrases). Only the
training text changes: the order_v1 training phrases, plus clauses cut from
whichever reference sources a condition names.

Leak rule. A reference clause is dropped when it contains a held-out phrase as
a run of words, or when it is itself a run of two or more words inside a
held-out phrase.
Without that rule the full Webster text would hand the test its own answers,
because the held-out Webster clauses were cut from the same book.

Thesaurus settings are chosen on a development split cut from the training
phrases, never on the held-out set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from pslm.bench.order_v1 import load, repo_root, score
from pslm.order.table import BigramTable, tokenize, unscramble
from pslm.refs import References, clauses, contains_any, sub_ngrams

HELD_SIZES = range(3, 9)
MAX_SYNONYMS = 20


def is_dev(phrase: str) -> bool:
    """About one training phrase in eight, by hash. Used only to choose thesaurus settings."""
    return hashlib.sha256(("dev:" + phrase).encode("utf-8")).digest()[0] < 32


class LeakFilter:
    def __init__(self, protected: list[list[str]]):
        self.full = {tuple(words) for words in protected}
        self.inside = sub_ngrams(protected, 2)
        self.dropped = 0

    def ok(self, words: list[str]) -> bool:
        if (2 <= len(words) <= 8 and tuple(words) in self.inside) or contains_any(words, self.full, HELD_SIZES):
            self.dropped += 1
            return False
        return True


def source_clauses(refs: References, name: str, kind: str) -> list[list[str]]:
    """Every clause one source offers for one kind, unfiltered, in file order."""
    source = next(s for s in refs.available(kind) if s.name == name)
    out = []
    for row in refs.rows(source, kind):
        if kind == "dictionary":
            for definition in row["defs"]:
                out.extend(clauses(definition))
        elif kind == "examples":
            out.extend(clauses(row["p"]))
        else:
            words = tokenize(row["p"])
            if len(words) >= 2:
                out.append(words)
    return out


class SynonymTable(BigramTable):
    """A follow-table that also asks: what follows words like A, and does A precede words like B?

    ``weight`` pseudo-observations are spread by the synonym estimate on each side.
    With weight 0 this is exactly ``BigramTable``.
    """

    def __init__(self):
        super().__init__()
        self.weight = 0.0
        self.synonyms: dict[str, list[str]] = {}
        self._cache: dict[tuple[str, str], int] = {}

    @classmethod
    def wrap(cls, table: BigramTable, weight: float, lookup) -> SynonymTable:
        """``lookup(word)`` returns candidate synonyms; only words the table has seen are kept."""
        new = cls()
        new.pair, new.first, new.unigram, new.total, new.phrases = (
            table.pair, table.first, table.unigram, table.total, table.phrases)
        new.weight = weight
        new._lookup = lookup
        return new

    def _syn(self, word: str) -> list[str]:
        found = self.synonyms.get(word)
        if found is None:
            known = [w for w in self._lookup(word) if w != word and (w in self.first or w in self.unigram)]
            known.sort(key=lambda w: (-(self.first.get(w, 0) + self.unigram.get(w, 0)), w))
            found = known[:MAX_SYNONYMS]
            self.synonyms[word] = found
        return found

    def score(self, left: str, right: str) -> int:
        key = (left, right)
        cached = self._cache.get(key)
        if cached is None:
            cached = int(round(1000.0 * math.log2(self.prob(left, right))))
            self._cache[key] = cached
        return cached

    def prob(self, left: str, right: str) -> float:
        key = (left, right)
        share = self.share(right)
        top = self.pair.get(key, 0) + 0.5 * share
        bottom = self.first.get(left, 0) + 0.5
        if self.weight:
            like_left = self._syn(left)
            mass = sum(self.first.get(w, 0) for w in like_left)
            if mass:
                top += self.weight * sum(self.pair.get((w, right), 0) for w in like_left) / mass
                bottom += self.weight
            like_right = self._syn(right)
            seen_left = self.first.get(left, 0)
            if like_right and seen_left:
                group = sum(self.unigram.get(w, 0) for w in like_right) + self.unigram.get(right, 0)
                if group:
                    follows = sum(self.pair.get((left, w), 0) for w in like_right) + self.pair.get(key, 0)
                    top += self.weight * (follows / seen_left) * (self.unigram.get(right, 0) + 1) / (group + 1)
                    bottom += self.weight
        return top / bottom


def answers(table: BigramTable, rows: list[dict]) -> list[list[str]]:
    return [unscramble(table, row["phrase"].split()) for row in rows]


def evaluate(table: BigramTable, rows: list[dict]) -> dict:
    return score(rows, answers(table, rows))


def paired(rows: list[dict], before: list[list[str]], after: list[list[str]]) -> dict:
    """Phrases one method gets and the other misses, with an exact two-sided sign test."""
    truth = [row["phrase"].split() for row in rows]
    gained = sum(a == t and b != t for t, b, a in zip(truth, before, after))
    lost = sum(a != t and b == t for t, b, a in zip(truth, before, after))
    n, k = gained + lost, min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) if n else 1.0
    return {"gained": gained, "lost": lost, "p_value": min(1.0, 2 * tail)}


CONDITIONS = [
    ("base", []),
    ("base + webster1913 definitions", [("webster1913", "dictionary")]),
    ("base + oewn2024 definitions", [("oewn2024", "dictionary")]),
    ("base + oewn2024 examples", [("oewn2024", "examples")]),
    ("base + idioms and phrase book", [("magpie", "idioms"), ("repo_phrasebook", "phrasebook")]),
    ("base + both dictionaries", [("webster1913", "dictionary"), ("oewn2024", "dictionary")]),
    ("base + everything", [("webster1913", "dictionary"), ("oewn2024", "dictionary"), ("oewn2024", "examples"),
                           ("magpie", "idioms"), ("repo_phrasebook", "phrasebook")]),
]
THESAURUS_GRID = [(w, m, names) for w in (0.5, 2.0, 8.0) for m, names in
                  ((1, ("oewn2024",)), (1, ("moby",)), (1, ("oewn2024", "moby")), (2, ("oewn2024", "moby")))]


def run(log=print) -> list[dict]:
    refs = References()
    train_rows, held = load("train"), load("heldout")
    base = [row["phrase"].split() for row in train_rows]
    held_words = [row["phrase"].split() for row in held]
    wanted = sorted({pair for _name, pairs in CONDITIONS for pair in pairs})
    raw = {pair: source_clauses(refs, *pair) for pair in wanted}
    if refs.missing:
        raise SystemExit(f"missing reference files {refs.missing}; run scripts/fetch_refs.py first")

    def build(pairs, protected, base_phrases):
        leak = LeakFilter(protected)
        table = BigramTable.from_phrases(base_phrases)
        added = 0
        for pair in pairs:
            for words in raw[pair]:
                if leak.ok(words):
                    added += 1
                    chain = ["<s>"] + words + ["</s>"]
                    for left, right in zip(chain, chain[1:]):
                        table.pair[(left, right)] += 1
                        table.first[left] += 1
                        table.unigram[right] += 1
                        table.total += 1
            table.phrases = len(base_phrases) + added
        return table, added, leak.dropped

    reports = []
    tables = {}
    for name, pairs in CONDITIONS:
        table, added, dropped = build(pairs, held_words, base)
        report = evaluate(table, held)
        report.update({"condition": name, "sources": [f"{n}:{k}" for n, k in pairs], "clauses_added": added,
                       "clauses_dropped_by_leak_rule": dropped, "table_entries": table.entries(),
                       "train_phrases": table.phrases, "thesaurus": None})
        reports.append(report)
        log(f"{name}: {report['exact']:.3f}")
        if name in ("base", "base + everything"):
            tables[name] = table

    # Thesaurus settings: chosen on a development split of the training phrases.
    dev = [row for row in train_rows if is_dev(row["phrase"])]
    dev_words = [row["phrase"].split() for row in dev]
    rest = [row["phrase"].split() for row in train_rows if not is_dev(row["phrase"])]
    dev_table, _added, _dropped = build(CONDITIONS[-1][1], held_words + dev_words, rest)
    plain_dev = evaluate(dev_table, dev)["exact"]
    grid = []
    for weight, min_sources, names in THESAURUS_GRID:
        lookup_refs = References(only=names)
        lookup = lambda word, r=lookup_refs, m=min_sources: r.synonyms(word, m)  # noqa: E731
        exact = evaluate(SynonymTable.wrap(dev_table, weight, lookup), dev)["exact"]
        grid.append({"dev_exact": exact, "min_sources": min_sources, "thesauri": list(names), "weight": weight})
        log(f"dev  weight {weight} min_sources {min_sources} {names}: {exact:.4f} (plain {plain_dev:.4f})")
    best = max(grid, key=lambda g: (g["dev_exact"], -g["weight"]))
    del dev_table

    lookup_refs = References(only=best["thesauri"])
    lookup = lambda word: lookup_refs.synonyms(word, best["min_sources"])  # noqa: E731
    for name in ("base", "base + everything"):
        table = SynonymTable.wrap(tables[name], best["weight"], lookup)
        with_thesaurus = answers(table, held)
        report = score(held, with_thesaurus)
        report["paired_against_same_text_without_thesaurus"] = paired(held, answers(tables[name], held), with_thesaurus)
        report.update({"condition": name + " + thesaurus", "sources": next(
            [f"{n}:{k}" for n, k in pairs] for cname, pairs in CONDITIONS if cname == name),
            "table_entries": table.entries(), "train_phrases": table.phrases,
            "thesaurus": {**best, "dev_plain_exact": plain_dev, "dev_phrases": len(dev), "grid": grid}})
        reports.append(report)
        log(f"{report['condition']}: {report['exact']:.3f}")
    return reports


def render(reports: list[dict]) -> str:
    lines = ["| training text | phrases | table entries | exact | 95% interval | neighbours kept | descriptions | webster |",
             "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for r in reports:
        low, high = r["exact_ci95"]
        lines.append(
            f"| {r['condition']} | {r['train_phrases']} | {r['table_entries']} | {r['exact']:.3f} | {low:.3f} to {high:.3f} | "
            f"{r['pairs']:.3f} | {r['by_source']['descriptions']['exact']:.3f} | {r['by_source']['webster']['exact']:.3f} |")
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
        registry = json.loads((root / "data/refs/registry.json").read_text(encoding="utf-8"))
        stamp = {
            "commit": commit, "kind": "order_v2",
            "heldout_sha256": hashlib.sha256((root / "data/order/order_v1_heldout.jsonl").read_bytes()).hexdigest(),
            "source_sha256": {s["name"]: s["sha256"] for s in registry["sources"] if s.get("sha256")},
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with (root / "benchmarks" / "order_v2_results.jsonl").open("a", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps({**report, **stamp}, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
