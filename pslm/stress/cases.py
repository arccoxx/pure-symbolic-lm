"""Frozen adversarial items. Difficulty 1 is the easiest threshold."""

from __future__ import annotations

# expect: unknown, contradiction, cmu_or_unknown, gold
CASES = [
    {"family": "homograph", "level": 1, "task": "spelling-to-sound", "input": "read", "expect": "cmu_or_unknown"},
    {"family": "homograph", "level": 1, "task": "spelling-to-sound", "input": "lead", "expect": "cmu_or_unknown"},
    {"family": "homograph", "level": 1, "task": "spelling-to-sound", "input": "wind", "expect": "cmu_or_unknown"},
    {"family": "ough", "level": 2, "task": "spelling-to-sound", "input": "though", "expect": "cmu_or_unknown"},
    {"family": "ough", "level": 2, "task": "spelling-to-sound", "input": "through", "expect": "cmu_or_unknown"},
    {"family": "ough", "level": 2, "task": "spelling-to-sound", "input": "tough", "expect": "cmu_or_unknown"},
    {"family": "ough", "level": 2, "task": "spelling-to-sound", "input": "cough", "expect": "cmu_or_unknown"},
    {"family": "silent", "level": 3, "task": "spelling-to-sound", "input": "knight", "expect": "cmu_or_unknown"},
    {"family": "silent", "level": 3, "task": "spelling-to-sound", "input": "honest", "expect": "cmu_or_unknown"},
    {"family": "silent", "level": 3, "task": "spelling-to-sound", "input": "wrist", "expect": "cmu_or_unknown"},
    {"family": "loanword", "level": 4, "task": "spelling-to-sound", "input": "ballet", "expect": "cmu_or_unknown"},
    {"family": "loanword", "level": 4, "task": "spelling-to-sound", "input": "genre", "expect": "cmu_or_unknown"},
    {"family": "loanword", "level": 4, "task": "spelling-to-sound", "input": "tsunami", "expect": "cmu_or_unknown"},
    {"family": "typo", "level": 1, "task": "phrasebook", "input": "thnak you", "expect": "unknown"},
    {"family": "typo", "level": 1, "task": "word-composition", "input": "happyness", "expect": "unknown"},
    {"family": "neologism", "level": 2, "task": "define", "input": "yeet", "expect": "unknown"},
    {"family": "neologism", "level": 2, "task": "describe", "input": "yeet", "expect": "unknown"},
    {"family": "idiom", "level": 3, "task": "phrasebook", "input": "kick the bucket", "expect": "unknown"},
    {"family": "idiom", "level": 3, "task": "phrasebook", "input": "break a leg", "expect": "unknown"},
    {"family": "oov-phrase", "level": 4, "task": "phrasebook", "input": "where is the quantum bakery", "expect": "unknown"},
    {"family": "ontology-ok", "level": 1, "task": "ontology", "input": "pslfixok IsA", "expect": "gold", "gold": "pslfixkind"},
    {"family": "ontology-cycle", "level": 2, "task": "ontology", "input": "pslfixa IsA", "expect": "contradiction"},
    {"family": "ontology-partof", "level": 3, "task": "ontology", "input": "pslfixp PartOf", "expect": "contradiction"},
    {"family": "ontology-long-cycle", "level": 4, "task": "ontology", "input": "pslfixc1 IsA", "expect": "contradiction"},
]

CORRECTIONS = [
    {"k": "pslfixok|IsA|pslfixkind", "kind": "ontology", "o": "pslfixkind", "op": "add", "r": "IsA", "s": "pslfixok"},
    {"k": "pslfixa|IsA|pslfixb", "kind": "ontology", "o": "pslfixb", "op": "add", "r": "IsA", "s": "pslfixa"},
    {"k": "pslfixb|IsA|pslfixa", "kind": "ontology", "o": "pslfixa", "op": "add", "r": "IsA", "s": "pslfixb"},
    {"k": "pslfixp|PartOf|pslfixq", "kind": "ontology", "o": "pslfixq", "op": "add", "r": "PartOf", "s": "pslfixp"},
    {"k": "pslfixp|PartOf|pslfixr", "kind": "ontology", "o": "pslfixr", "op": "add", "r": "PartOf", "s": "pslfixp"},
    {"k": "pslfixp|PartOf", "kind": "ontology", "op": "contradict", "r": "PartOf", "s": "pslfixp"},
    {"k": "pslfixc1|IsA|pslfixc2", "kind": "ontology", "o": "pslfixc2", "op": "add", "r": "IsA", "s": "pslfixc1"},
    {"k": "pslfixc2|IsA|pslfixc3", "kind": "ontology", "o": "pslfixc3", "op": "add", "r": "IsA", "s": "pslfixc2"},
    {"k": "pslfixc3|IsA|pslfixc1", "kind": "ontology", "o": "pslfixc1", "op": "add", "r": "IsA", "s": "pslfixc3"},
]
