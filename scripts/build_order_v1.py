#!/usr/bin/env python3
"""Freeze the word-order set from the stack: short phrases, split into train and held-out.

Sources, both already in data/stack:
- ``descriptions``: English Wikipedia short descriptions (complete phrases).
- ``webster``: clauses cut from the Webster 1913 glosses. The glosses in the stack are
  truncated, so some clauses are fragments. They are kept and labelled.

A phrase is kept when it has 3 to 8 words. Duplicates are removed across both sources.
A phrase goes to held-out when the first byte of sha256(phrase) is below 51 (about 20%),
so the split does not depend on file order.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pslm.order.table import tokenize  # noqa: E402

PLAIN = re.compile(r"[A-Za-z' ,\-]+")


def phrases_from_stack(stack: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in (stack / "descriptions_top5k.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        text = json.loads(line)["d"]
        words = tokenize(text)
        if 3 <= len(words) <= 8 and PLAIN.fullmatch(text):
            found.setdefault(" ".join(words), "descriptions")
    for line in (stack / "webster_top5k.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        gloss = re.sub(r"\[[^\]]*\]|\([^)]*\)|\"[^\"]*\"", "", json.loads(line)["g"])
        for clause in re.split(r"[;.:]|\d+\.|--|Defn", gloss):
            clause = clause.strip()
            words = tokenize(clause)
            if 3 <= len(words) <= 8 and PLAIN.fullmatch(clause):
                found.setdefault(" ".join(words), "webster")
    return found


def main() -> int:
    found = phrases_from_stack(REPO / "data" / "stack")
    train, held = [], []
    for phrase in sorted(found):
        row = {"phrase": phrase, "source": found[phrase], "words": len(phrase.split())}
        byte = hashlib.sha256(phrase.encode("utf-8")).digest()[0]
        (held if byte < 51 else train).append(row)
    out = REPO / "data" / "order"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"phrases": len(found)}
    for name, rows in (("train", train), ("heldout", held)):
        path = out / f"order_v1_{name}.jsonl"
        path.write_text(
            "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rows) + "\n", encoding="utf-8"
        )
        meta[f"{name}_rows"] = len(rows)
        meta[f"{name}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "order_v1_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
