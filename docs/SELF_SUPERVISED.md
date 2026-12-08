# Self-supervised mode

Default off. `Settings.self_supervised_enabled` is false, and `pslm/core` does not import `pslm/selfsup`. With the flag off, `answer` returns the frozen engine object unchanged.

The mode does not use `data/train/*.jsonl` gold. Sequences are built from files already in `data/stack`:

| source | what becomes a sequence |
| --- | --- |
| `frequency_top5k.txt` | letters of a word, plus a `$` end mark |
| `nrl_rules.json` applied to that word | the same letters, a `\|` boundary, then the NRL phoneme tokens. This is the shipped rule file, not CMUdict and not the train split |
| `morph_roots.txt` plus the affix table | letters, a boundary, then morpheme pieces when the affix rule applies |
| `phrasebook.jsonl` | the phrase's words, a boundary, then the gloss words stored in that file |
| `ontology_edges.tsv` with `ontology_strings.txt` | a deterministic sample of at most 2000 triples `(subject, relation, object, $)`, kept when `sha256(query + object)` mod 40 is 0 |

Homograph spellings are omitted from phoneme sequences so the builder does not pick one of two readings. sha256 values of the source files are the ones in `data/stack/manifest.json`. A benchmark run appends those hashes, the corpus sha, and the ledger sha to `data/self_supervised/provenance.jsonl`.

Held-out v2 and the stress file are removed by the sha256 of the lowercased input string before the reserve split. They stay the evaluation sets.

The witness reserve is the fifth of the remaining sequences whose hash bucket mod 5 is 0. It is never fitted. Each rotation draws up to 300 reserve rows, ordered by `sha256(seed:rotation:sample_sha)`, and appends them to `data/self_supervised/witness_ledger.jsonl`. A sha in that ledger is retired: later training streams drop it, and later draws skip it.

The signed residual and the acceptance rule are defined in `pslm/selfsup/residual.py`. The non-negative residual is the count of misses. A change is kept only when that count falls. Halt is `fixed_point` or `budget_exhausted`.

This mode does not import the cybernetic-core or math-layer work on the separate PSL-8 branch. The shared idea is only the fixed-point halt already written in `docs/CYBERNETIC_CORE.md`: stop when the table stops changing and the probe matches, otherwise stop at a budget. The probe here is a set of unambiguous training contexts, not the witness set. The witness set is an evaluation ledger, not a self-model.
