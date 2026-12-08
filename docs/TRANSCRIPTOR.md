# Transcriptor

The transcriptor is the substrate. pure-symbolic-lm is a consumer.

The substrate is a circuit that maps one discrete symbol system onto another: a deterministic transducer over finite alphabets. Text, in that sense, is a transformation between symbol systems. This repository does not import the substrate from the network and does not depend on a separately installed package.

## Vendoring

The runtime source of truth is `vendor/transcriptor/`. Upstream is https://github.com/arccoxx/transcriptor.

`vendor/transcriptor/UPSTREAM.md` has two records. The first is `main` at `3c14215430b5f9caa482809f49ec82e5ebdc62ee`, which is `README.md` only. The second is `674b1e5d228604f2d07781faf8f2963452ce3bed` on `cursor/transcriptor-concept-docs-9024` (open upstream pull request 1): `docs/ARCHITECTURE.md`, `docs/CHOMSKY.md`, `docs/KOLMOGOROV.md`, and `docs/PRIOR_ART.md`. Those files are documentation. `CORE_CIRCUIT.md`, `LANGUAGE_SCOPE.md`, and `CONSUMERS.md` were still absent. The vendored core follows that architecture, and the policy is to mirror the code back upstream.

Upstream pull request 2 (`7399e7620039c0dceb1892f12037fc5c3dafa1b4`) adds `docs/CORE_CIRCUIT.md`, `docs/LANGUAGE_SCOPE.md`, `docs/CONSUMERS.md`, and `docs/RELATED_HARDWARE.md`. `CONSUMERS.md` says this repository should not contain the transducer. The owner reversed that: the vendored copy is the runtime source of truth, and the same code is mirrored upstream. `pslm/core` still does not call it. `tests/test_vendor_transcriptor.py` imports the package and checks that a core answer is byte-identical before and after that import.

## What the vendored core implements

- Finite alphabets of any size, including empty and singleton. Symbol names are interned: the same name is the same object.
- Deterministic Mealy tables. A row is state × input symbol → next state × output string. The output string may be empty. A missing row, a symbol outside the alphabet, or two rows that disagree yields the string `unknown` and a trace id. The circuit does not substitute a nearby symbol. The acceptance examples are Caesar (`KHOOR` → `IFMMP`, with the wrap `Y` → `B` → `Z`) and hex (`4B` → `5C`). Inverse is built only for a letter-to-letter bijection.
- Canonical encoding `TTR1` (big-endian bytes, documented in `vendor/transcriptor/table.py`) and the same bits, most-significant bit first. Insertion order does not change the bytes. A conflicted table has no encoding, because writing one would choose a row.
- Composition. `compose(outer, inner)` is one finite table for outer ∘ inner. Its output on every input equals running inner, then outer. Pushdown composition raises `NotImplementedError`. That class is not closed under composition, and the composite is not invented.
- A level tag on every machine: `regular` or `context-free`. The parity map sends `110` to `100`. The AND fold answers with the state after the stream; the empty stream stays at `1`. A trap step includes `offset`.
- Chomsky tiers, as an explicit registry. Regular (type-3) is the Mealy table. Context-free (type-2) is a pushdown interface plus one stack: real-time, deterministic, enough for aⁿbⁿ and for parentheses past any fixed depth. A depth-capped bracket map stays regular and abstains when the depth exceeds the cap. Context-sensitive (type-1) is declared and raises `NotImplementedError`; the upstream architecture does not run that tier. Recursively enumerable (type-0) raises `NotImplementedError` as well. That refusal is the architecture's unrestricted Diophantine tier. The bounded Caesar polynomial in `examples.py` only checks the table inside `k ∈ {-1, 0, 1}`. It is not a solver.

## Sync

Append a new record to `vendor/transcriptor/UPSTREAM.md` when a later upstream commit is absorbed. Do not rewrite the older record. Mirror behavioral changes back upstream in a pull request. This repository runs the vendored bytes either way.
