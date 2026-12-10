#!/usr/bin/env python3
"""Write the ConceptNet edges already in data/stack as a related-words reference source.

For each word: every word it is linked to by RelatedTo or IsA, in either direction.
Output: data/refs/local/conceptnet_top5k.thesaurus.jsonl (ConceptNet 5.7, CC BY-SA 4.0).
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KEEP = {"RelatedTo", "IsA"}


def main() -> int:
    stack = REPO / "data" / "stack"
    strings = (stack / "ontology_strings.txt").read_text(encoding="utf-8").splitlines()
    related: dict[str, list[str]] = {}
    for line in (stack / "ontology_edges.tsv").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        a, rel, b = (int(x) for x in line.split("\t"))
        if strings[rel] not in KEEP:
            continue
        left, right = strings[a].lower(), strings[b].lower()
        if left == right or not (left.isalpha() and right.isalpha()):
            continue
        for x, y in ((left, right), (right, left)):
            bucket = related.setdefault(x, [])
            if y not in bucket:
                bucket.append(y)
    out = REPO / "data" / "refs" / "local" / "conceptnet_top5k.thesaurus.jsonl"
    out.write_text(
        "".join(json.dumps({"w": w, "syn": related[w]}, sort_keys=True, separators=(",", ":")) + "\n" for w in sorted(related)),
        encoding="utf-8",
    )
    print(json.dumps({"words": len(related), "links": sum(len(v) for v in related.values()), "bytes": out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
