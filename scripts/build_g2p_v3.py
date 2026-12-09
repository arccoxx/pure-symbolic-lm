#!/usr/bin/env python3
"""Freeze the v3 spelling-to-sound benchmark: 5,000 CMUdict words.

Two strata of 2,500 words each, drawn with a fixed seed:

- ``common``: words that are in ``data/stack/frequency_top5k.txt``.
- ``random``: every other CMUdict word (this stratum is heavy in surnames
  and place names, because CMUdict is).

No word that appears as an input in any earlier train, held-out, or stress
file is eligible, so modes fitted on those files have not seen a v3 word.
Every pronunciation CMUdict lists is kept in ``golds``; ``gold`` is the first.

    python3 scripts/build_g2p_v3.py --cmudict /path/to/cmudict.dict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pslm.bench.cmu_map import load_cmudict_all  # noqa: E402

SEED = 20261209
PER_STRATUM = 2500
EARLIER_FILES = (
    "data/heldout/heldout.jsonl",
    "data/heldout/heldout_v2.jsonl",
    "data/train/train.jsonl",
    "data/train/train_v2.jsonl",
    "data/train/cybernetic_train.jsonl",
    "data/stress/stress.jsonl",
)


def earlier_inputs(repo: Path) -> set[str]:
    seen: set[str] = set()
    for name in EARLIER_FILES:
        for line in (repo / name).read_text(encoding="utf-8").splitlines():
            if line:
                seen.add(json.loads(line)["input"].strip().lower())
    return seen


def build(repo: Path, cmu_path: Path) -> tuple[list[dict], dict]:
    lexicon = load_cmudict_all(cmu_path)
    banned = earlier_inputs(repo)
    frequent = {
        line.strip().lower()
        for line in (repo / "data/stack/frequency_top5k.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    eligible = sorted(word for word in lexicon if len(word) >= 2 and word not in banned)
    common_pool = [word for word in eligible if word in frequent]
    random_pool = [word for word in eligible if word not in frequent]
    rng = random.Random(SEED)
    common = sorted(rng.sample(common_pool, PER_STRATUM))
    rand = sorted(rng.sample(random_pool, PER_STRATUM))
    rows = []
    for stratum, words in (("common", common), ("random", rand)):
        for word in words:
            golds = lexicon[word]
            rows.append(
                {
                    "gold": golds[0],
                    "golds": golds,
                    "id": f"g2p3-{word}",
                    "input": word,
                    "stratum": stratum,
                    "task": "spelling-to-sound",
                }
            )
    meta = {
        "cmudict_sha256": hashlib.sha256(cmu_path.read_bytes()).hexdigest(),
        "cmudict_words": len(lexicon),
        "common_pool": len(common_pool),
        "excluded_earlier_inputs": len(banned),
        "mapping": "data/phoneme_map.json",
        "per_stratum": PER_STRATUM,
        "random_pool": len(random_pool),
        "rows": len(rows),
        "seed": SEED,
    }
    return rows, meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmudict", default="/tmp/pslm-probe/cmudict.dict")
    args = parser.parse_args()
    cmu_path = Path(args.cmudict)
    if not cmu_path.exists():
        raise SystemExit(f"missing {cmu_path}; download cmudict.dict (see data/phoneme_map.json source_url)")
    rows, meta = build(REPO, cmu_path)
    out = REPO / "data" / "heldout" / "g2p_v3.jsonl"
    text = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), sort_keys=True) for r in rows) + "\n"
    out.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.parent / "g2p_v3.sha256").write_text(digest + "  g2p_v3.jsonl\n", encoding="utf-8")
    meta["g2p_v3_sha256"] = digest
    (out.parent / "g2p_v3_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
