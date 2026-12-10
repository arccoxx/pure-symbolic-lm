#!/usr/bin/env python3
"""Freeze the definition-to-word test.

A candidate is a word from data/stack/frequency_top5k.txt (3 letters or more) that has an
entry in all three dictionaries. Its query is its first Open English WordNet definition.
The model never sees WordNet: it must name the word from what Webster 1913 and Wiktionary
say about every candidate.

A query is dropped when it contains the word itself, or when its words appear as one run
inside a Webster or Wiktionary definition of that word. About a quarter of the rest are
marked dev, by hash, for choosing settings.

Needs the reference cache: python3 scripts/fetch_refs.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pslm.order.table import tokenize  # noqa: E402
from pslm.refs import References  # noqa: E402

QUERY_SOURCE = "oewn2024"
KNOWLEDGE = ("webster1913", "wiktionary_en")


def main() -> int:
    refs = References()
    defs = refs._load_defs()
    missing = [name for name in (QUERY_SOURCE, *KNOWLEDGE) if name not in defs]
    if missing:
        raise SystemExit(f"missing dictionaries {missing}; run scripts/fetch_refs.py first")
    top = [line.strip().lower() for line in (REPO / "data/stack/frequency_top5k.txt").read_text().splitlines()]
    rows, dropped_self, dropped_verbatim = [], 0, 0
    for word in dict.fromkeys(top):
        if not (word.isalpha() and len(word) >= 3) or any(word not in defs[name] for name in (QUERY_SOURCE, *KNOWLEDGE)):
            continue
        query = defs[QUERY_SOURCE][word][0]
        tokens = tokenize(query)
        if word in tokens:
            dropped_self += 1
            continue
        flat = " " + " ".join(tokens) + " "
        if any(flat in " " + " ".join(tokenize(d)) + " " for name in KNOWLEDGE for d in defs[name][word]):
            dropped_verbatim += 1
            continue
        split = "dev" if hashlib.sha256(("define:" + word).encode()).digest()[0] < 64 else "test"
        rows.append({"query": query, "split": split, "word": word})
    rows.sort(key=lambda row: row["word"])
    out = REPO / "data" / "define" / "define_v1.jsonl"
    out.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = {
        "candidates": len(rows), "dev": sum(r["split"] == "dev" for r in rows),
        "test": sum(r["split"] == "test" for r in rows), "dropped_contains_word": dropped_self,
        "dropped_verbatim_in_knowledge": dropped_verbatim, "query_source": QUERY_SOURCE,
        "query_licence": "Open English WordNet 2024, CC BY 4.0", "knowledge": list(KNOWLEDGE),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    (out.parent / "define_v1_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
