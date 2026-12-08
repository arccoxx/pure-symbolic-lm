#!/usr/bin/env python3
"""Freeze held-out v2. Spelling gold comes from CMUdict, not from NRL."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pslm.bench.cmu_map import load_cmudict
from pslm.core.engine import Engine

HELD_G2P = [
    "cat", "dog", "fish", "ship", "phone", "light", "house", "water",
    "green", "black", "small", "quick", "brown", "tree", "book", "happy",
    "music", "river", "bread", "chair", "horse", "cloud", "stone", "school",
]
PHRASE_HELD_IN = ["good morning", "thank you", "where is the station", "i need a doctor"]
PHRASE_TRAIN = ["good night", "excuse me", "how much does this cost", "the bill please"]
PHRASE_UNKNOWN = ["xyzzy plugh", "qwerty asdf", "blorp fnord", "zzzz qq qq"]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    cmu_path = Path("/tmp/pslm-probe/cmudict.dict")
    if not cmu_path.exists():
        raise SystemExit(f"missing {cmu_path}; download cmudict.dict there first")
    lexicon = load_cmudict(cmu_path)
    missing = [word for word in HELD_G2P if word not in lexicon]
    if missing:
        raise SystemExit(f"held-out words missing from CMUdict: {missing}")
    engine = Engine(repo / "data" / "stack")
    held = []
    train = []
    for word in HELD_G2P:
        held.append({"gold": lexicon[word], "id": f"g2p-{word}", "input": word, "task": "spelling-to-sound"})
    train_words = [
        word
        for word in sorted(lexicon)
        if word not in set(HELD_G2P) and 3 <= len(word) <= 8
    ][::19][:320]
    for word in train_words:
        train.append({"gold": lexicon[word], "id": f"g2p-{word}", "input": word, "task": "spelling-to-sound"})

    morph_held = []
    morph_train = []
    for root in sorted(engine.morphology.roots):
        for surface in (f"un{root}", f"{root}ing", f"{root}ness", f"re{root}"):
            output, status, _trace = engine.morphology.compose(surface)
            if status != "ok":
                continue
            bucket = morph_held if len(morph_held) < 12 else morph_train
            if len(morph_held) >= 12 and len(morph_train) >= 24:
                break
            bucket.append({"gold": output, "id": f"morph-{surface}", "input": surface, "task": "word-composition"})
        if len(morph_held) >= 12 and len(morph_train) >= 24:
            break
    held.extend(morph_held)
    train.extend(morph_train)

    for key in PHRASE_HELD_IN:
        held.append({"gold": engine.phrasebook.entries[key], "id": f"phr-{key}", "input": key, "task": "phrasebook"})
    for key in PHRASE_TRAIN:
        train.append({"gold": engine.phrasebook.entries[key], "id": f"phr-{key}", "input": key, "task": "phrasebook"})
    for key in PHRASE_UNKNOWN:
        held.append({"gold": "unknown", "id": f"phr-{key}", "input": key, "task": "phrasebook"})

    edges = []
    for (sid, rid), objects in engine.ontology.forward.items():
        if not objects:
            continue
        subj = engine.ontology.strings[sid]
        rel = engine.ontology.strings[rid]
        if " " in subj or not subj.isalpha():
            continue
        names = "|".join(sorted(engine.ontology.strings[index] for index in objects))
        edges.append((f"{subj} {rel}", names))
    edges.sort()
    for text, gold in edges[:6]:
        held.append({"gold": gold, "id": f"onto-{text}", "input": text, "task": "ontology"})
    for text, gold in edges[6:18]:
        train.append({"gold": gold, "id": f"onto-{text}", "input": text, "task": "ontology"})
    for text in ("zzzz IsA", "qqqq PartOf", "blorp UsedFor", "fnord RelatedTo"):
        held.append({"gold": "unknown", "id": f"onto-{text}", "input": text, "task": "ontology"})

    held_ids = {(row["task"], row["input"]) for row in held}
    train = [row for row in train if (row["task"], row["input"]) not in held_ids]
    _write(repo / "data" / "heldout" / "heldout_v2.jsonl", held)
    _write(repo / "data" / "train" / "train_v2.jsonl", train)
    digest = hashlib.sha256((repo / "data" / "heldout" / "heldout_v2.jsonl").read_bytes()).hexdigest()
    (repo / "data" / "heldout" / "heldout_v2.sha256").write_text(digest + "  heldout_v2.jsonl\n", encoding="utf-8")
    cmu_sha = hashlib.sha256(cmu_path.read_bytes()).hexdigest()
    meta = {
        "cmudict_sha256": cmu_sha,
        "heldout_sha256": digest,
        "heldout_g2p": len(HELD_G2P),
        "mapping": "data/phoneme_map.json",
        "train_rows": len(train),
    }
    (repo / "data" / "heldout" / "v2_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
