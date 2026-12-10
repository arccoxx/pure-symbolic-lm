"""Which "words like this one" source helps word order most?

    python3 -m pslm.bench.order_v4 [--append]     # appends to benchmarks/order_v4_results.jsonl

Everything is as in order_v3 (same text, same three-word Bayesian mixture, same
prior strength). Only the source of related words changes:

- moby, oewn2024, conceptnet_top5k: the registered thesauri, alone or combined.
- agree2: words that at least two of the three list.
- neighbours: no thesaurus. For each word, the 20 words that occur in the most
  similar positions in the training text itself. This is a count-based word
  embedding: each word is the vector of what precedes and follows it (PPMI
  weights), compared by cosine. No network and no outside data.

The option is chosen on the development split. Held-out scores are reported
for the chosen option and, labelled as such, for the others.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone

import numpy as np
from scipy import sparse

from pslm.bench.order_v1 import load, repo_root, score
from pslm.bench.order_v2 import CONDITIONS, SynonymTable, is_dev, paired, source_clauses
from pslm.bench.order_v3 import answers3, build
from pslm.order.table import END, START
from pslm.refs import References

WEIGHT = 8.0
STRENGTH = 64.0          # chosen in order_v3 on the development split
CONTEXT_WORDS = 5000
MIN_COUNT = 20
NEIGHBOURS = 20
THESAURI = ("moby", "oewn2024", "conceptnet_top5k")


def context_vectors(table):
    """``(words, index, unit)``: one unit-length PPMI vector per word seen at least ``MIN_COUNT`` times."""
    freq = {w: table.first.get(w, 0) + table.unigram.get(w, 0) for w in set(table.first) | set(table.unigram)}
    contexts = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:CONTEXT_WORDS]]
    column = {w: i for i, w in enumerate(contexts)}
    rows = sorted(w for w, n in freq.items() if n >= MIN_COUNT and w not in (START, END))
    index = {w: i for i, w in enumerate(rows)}
    r, c, v = [], [], []
    for (left, right), count in table.pair.items():
        if left in index and right in column:            # right-hand context of `left`
            r.append(index[left]); c.append(column[right]); v.append(count)
        if right in index and left in column:            # left-hand context of `right`
            r.append(index[right]); c.append(len(contexts) + column[left]); v.append(count)
    matrix = sparse.csr_matrix((np.array(v, dtype=np.float64), (r, c)), shape=(len(rows), 2 * len(contexts)))
    total = matrix.sum()
    row_sum = np.asarray(matrix.sum(axis=1)).ravel()
    col_sum = np.asarray(matrix.sum(axis=0)).ravel()
    coo = matrix.tocoo()
    pmi = np.log2(coo.data * total / (row_sum[coo.row] * col_sum[coo.col]))
    keep = pmi > 0
    ppmi = sparse.csr_matrix((pmi[keep], (coo.row[keep], coo.col[keep])), shape=matrix.shape)
    norm = np.sqrt(np.asarray(ppmi.multiply(ppmi).sum(axis=1)).ravel())
    norm[norm == 0] = 1.0
    unit = sparse.csr_matrix(sparse.diags(1.0 / norm) @ ppmi)
    return rows, index, unit


def neighbours(table, wanted) -> dict[str, list[str]]:
    """Count-based nearest words for each word in ``wanted``. Vectors: left and right neighbours, PPMI."""
    rows, index, unit = context_vectors(table)
    asked = sorted(w for w in wanted if w in index)
    out: dict[str, list[str]] = {}
    for start in range(0, len(asked), 500):
        block = asked[start : start + 500]
        sims = (unit[[index[w] for w in block]] @ unit.T).toarray()
        for position, word in enumerate(block):
            row = sims[position]
            row[index[word]] = -1.0
            top = np.argpartition(-row, NEIGHBOURS)[:NEIGHBOURS]
            top = sorted(top, key=lambda i: (-row[i], rows[i]))
            out[word] = [rows[i] for i in top if row[i] > 0]
    return out


def options(table, wanted):
    """name -> lookup(word). Built against one table, because neighbours come from that table."""
    found = {}
    for name in THESAURI:
        refs = References(only=(name,))
        found[name] = lambda word, r=refs: r.synonyms(word)
    everything = References(only=THESAURI)
    found["moby + oewn2024 + conceptnet_top5k"] = lambda word: everything.synonyms(word)
    found["agree2 (two of the three thesauri)"] = lambda word: everything.synonyms(word, 2)
    near = neighbours(table, wanted)
    found["neighbours (count-based, no thesaurus)"] = lambda word: near.get(word, [])
    moby = References(only=("moby",))
    found["moby + neighbours"] = lambda word: list(dict.fromkeys(list(near.get(word, [])) + list(moby.synonyms(word))))
    return found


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
    dev_scores = {}
    for name, lookup in options(dev_table, dev_vocab).items():
        dev_tri.bigram = SynonymTable.wrap(dev_table, WEIGHT, lookup)
        dev_tri._cache.clear()
        dev_scores[name] = score(dev, answers3(dev_tri, dev))["exact"]
        log(f"dev {name}: {dev_scores[name]:.4f}")
    chosen = max(dev_scores, key=lambda k: (dev_scores[k], k))
    del dev_table, dev_tri

    held_vocab = {w for p in held_words for w in p}
    table, trigram = build(base, extra, held_words, held_vocab | markers)
    trigram.strength = STRENGTH
    lookups = options(table, held_vocab)
    reports, given = [], {}
    for name, lookup in lookups.items():
        trigram.bigram = SynonymTable.wrap(table, WEIGHT, lookup)
        trigram._cache.clear()
        given[name] = answers3(trigram, held)
    for name in lookups:
        report = score(held, given[name])
        report.update({"related_words": name, "dev_exact": dev_scores[name], "chosen_on_dev": name == chosen,
                       "dev_phrases": len(dev), "weight": WEIGHT, "prior_strength": STRENGTH})
        if name != "moby":
            report["paired_against_moby"] = paired(held, given["moby"], given[name])
        reports.append(report)
        log(f"held-out {name}: {report['exact']:.3f}" + ("   <- chosen on dev" if name == chosen else ""))
    return reports


def render(reports: list[dict]) -> str:
    lines = ["| related words from | dev | held-out exact | 95% interval | gained / lost against moby | p |",
             "| --- | ---: | ---: | --- | --- | ---: |"]
    for r in reports:
        low, high = r["exact_ci95"]
        pair = r.get("paired_against_moby")
        change = f"{pair['gained']} / {pair['lost']}" if pair else ""
        p = f"{pair['p_value']:.3g}" if pair else ""
        mark = " (chosen)" if r["chosen_on_dev"] else ""
        lines.append(f"| {r['related_words']}{mark} | {r['dev_exact']:.3f} | {r['exact']:.3f} | {low:.3f} to {high:.3f} | {change} | {p} |")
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
        stamp = {"commit": commit, "bench": "order_v4",
                 "heldout_sha256": hashlib.sha256((root / "data/order/order_v1_heldout.jsonl").read_bytes()).hexdigest(),
                 "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with (root / "benchmarks" / "order_v4_results.jsonl").open("a", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps({**report, **stamp}, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
