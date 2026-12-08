#!/usr/bin/env python3
"""Freeze the held-out set and the train split. Does not edit rules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pslm.core.engine import Engine

G2P_HELD = [
    "cat", "dog", "fish", "ship", "phone", "light", "house", "water",
    "green", "black", "small", "quick", "brown", "tree", "book", "happy",
    "music", "river", "bread", "chair", "horse", "cloud", "stone", "school",
]
G2P_TRAIN = [
    "map", "cup", "bird", "train", "garden", "letter", "window", "market",
    "silver", "yellow", "purple", "orange", "circle", "square", "bridge", "castle",
    "farmer", "winter", "summer", "spring", "mother", "father", "sister", "brother",
]
PHRASE_HELD_IN = ["good morning", "thank you", "where is the station", "i need a doctor"]
PHRASE_TRAIN = ["good night", "excuse me", "how much does this cost", "the bill please"]
PHRASE_UNKNOWN = ["xyzzy plugh", "qwerty asdf", "blorp fnord", "zzzz qq qq"]
PHRASE_FLEX = [
    ("please take me home", "a request for a ride home"),
    ("where can i buy a map", "a request for a map shop"),
    ("this soup is cold", "a complaint about the soup"),
    ("i have a reservation", "a statement that a booking exists"),
]


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    engine = Engine(repo / "data" / "stack")
    held = []
    train = []
    for word in G2P_HELD:
        output, status, _trace = engine.rules.translate(word)
        held.append({"gold": output if status == "ok" else "unknown", "id": f"g2p-{word}", "input": word, "task": "spelling-to-sound"})
    for word in G2P_TRAIN:
        output, status, _trace = engine.rules.translate(word)
        train.append({"gold": output if status == "ok" else "unknown", "id": f"g2p-{word}", "input": word, "task": "spelling-to-sound"})

    morph_held = []
    morph_train = []
    for root in sorted(engine.morphology.roots):
        for surface in (f"un{root}", f"{root}ing", f"{root}ness", f"re{root}"):
            output, status, _trace = engine.morphology.compose(surface)
            if status != "ok":
                continue
            bucket = morph_held if len(morph_held) < 16 else morph_train
            if len(morph_train) >= 16 and len(morph_held) >= 16:
                break
            bucket.append({"gold": output, "id": f"morph-{surface}", "input": surface, "task": "word-composition"})
        if len(morph_train) >= 16 and len(morph_held) >= 16:
            break
    held.extend(morph_held)
    train.extend(morph_train)

    for key in PHRASE_HELD_IN:
        held.append({"gold": engine.phrasebook.entries[key], "id": f"phr-{key}", "input": key, "task": "phrasebook"})
    for key in PHRASE_TRAIN:
        train.append({"gold": engine.phrasebook.entries[key], "id": f"phr-{key}", "input": key, "task": "phrasebook"})
    for key in PHRASE_UNKNOWN:
        held.append({"gold": "unknown", "id": f"phr-{key}", "input": key, "task": "phrasebook"})
    for key, gold in PHRASE_FLEX:
        held.append({"gold": gold, "id": f"phr-{key}", "input": key, "task": "phrasebook"})

    edges = []
    forward = engine.ontology.forward
    strings = engine.ontology.strings
    for (sid, rid), objects in forward.items():
        if not objects:
            continue
        subj = strings[sid]
        rel = strings[rid]
        names = "|".join(strings[i] for i in objects)
        edges.append((f"{subj} {rel}", names))
    edges.sort()
    onto_held = edges[:4]
    onto_train = edges[4:12]
    for text, gold in onto_held:
        held.append({"gold": gold, "id": f"onto-{text}", "input": text, "task": "ontology"})
    for text, gold in onto_train:
        train.append({"gold": gold, "id": f"onto-{text}", "input": text, "task": "ontology"})
    for text in ("zzzz IsA", "qqqq PartOf", "blorp UsedFor", "fnord RelatedTo"):
        held.append({"gold": "unknown", "id": f"onto-{text}", "input": text, "task": "ontology"})
    for text, gold in (
        ("dream IsA dragon", "dragon"),
        ("moon PartOf bicycle", "bicycle"),
        ("shadow UsedFor soup", "soup"),
        ("echo RelatedTo marble", "marble"),
    ):
        held.append({"gold": gold, "id": f"onto-flex-{text}", "input": text, "task": "ontology"})

    held_ids = {row["id"] for row in held}
    train = [row for row in train if row["id"] not in held_ids]
    _write(repo / "data" / "heldout" / "heldout.jsonl", held)
    _write(repo / "data" / "train" / "train.jsonl", train)
    digest = hashlib.sha256((repo / "data" / "heldout" / "heldout.jsonl").read_bytes()).hexdigest()
    (repo / "data" / "heldout" / "heldout.sha256").write_text(digest + "\n", encoding="utf-8")
    print(json.dumps({"heldout": len(held), "train": len(train), "sha256": digest}))
    return 0


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
