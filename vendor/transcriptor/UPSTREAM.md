# Upstream

This directory is the runtime copy of the transcriptor core used by pure-symbolic-lm. The vendored bytes are the source of truth for this repository. Upstream has no library code yet, so this copy was written from the spec. The policy is to mirror that copy back upstream. The pure-symbolic-lm pull request that added this file records whether the upstream pull request could be opened.

Later syncs append a new record below. Earlier records stay.

## Record 1

- Date: 2026-12-08
- Upstream repository: https://github.com/arccoxx/transcriptor
- Upstream commit: `3c14215430b5f9caa482809f49ec82e5ebdc62ee` (branch `main`, the initial commit; it was also `HEAD` when this record was written)
- What that commit contains: `README.md` only. The README defines the transcriptor as a circuit that maps one encoding or encryption directly to another, treating text as a transformation between discrete symbol systems. Concept and architecture by Aidan Collins.
- Branches and pull requests at the time of this record: `main` only. No other branches. No open or closed pull requests.
- Design documents named for this vendoring and absent from every upstream branch: `docs/ARCHITECTURE.md`, `PRIOR_ART.md`, `CHOMSKY.md`, `KOLMOGOROV.md`, `CORE_CIRCUIT.md`, `LANGUAGE_SCOPE.md`, `CONSUMERS.md`.
- Consequence: the Python in this directory was written here from that README plus the behavioral spec for the vendor (finite alphabets and symbol interning, deterministic Mealy tables with canonical `TTR1` byte and bit encodings, composition, Chomsky tiers with context-sensitive and recursively enumerable refused). It was not copied from upstream source, because upstream had none.

## Record 2

- Date: 2026-12-08
- Upstream repository: https://github.com/arccoxx/transcriptor
- Upstream commit: `674b1e5d228604f2d07781faf8f2963452ce3bed` on branch `cursor/transcriptor-concept-docs-9024`, which is also the head of open pull request 1 against `main`. `main` was still `3c14215430b5f9caa482809f49ec82e5ebdc62ee`.
- What that commit contains: `README.md`, `docs/ARCHITECTURE.md`, `docs/CHOMSKY.md`, `docs/KOLMOGOROV.md`, `docs/PRIOR_ART.md`. Documentation only. The commit message says there is no implementation.
- Still absent on every branch and pull request: `CORE_CIRCUIT.md`, `LANGUAGE_SCOPE.md`, `CONSUMERS.md`.
- What this copy took from that commit: the regular core is an unweighted Mealy table; a run that sees a symbol outside the alphabet, a missing row, or two disagreeing rows returns `unknown` and a trace id (`symbol-outside-alphabet`, `no-transition`, `conflict`) and does not substitute a symbol; the acceptance examples are Caesar `KHOOR → IFMMP`, the wrap `Y → B → Z`, and hex `4B → 5C`; inverse exists only for a letter-to-letter bijection; pushdown composition is refused because that class is not closed; the architecture's Diophantine tier is the recursively enumerable refusal, and the bounded Caesar polynomial in `examples.py` only enumerates `k ∈ {-1, 0, 1}` so it can be checked against the table. Context-sensitive stays declared and refused. The architecture says it is not a tier they run.

## Record 3

- Date: 2026-12-08
- Upstream repository: https://github.com/arccoxx/transcriptor
- Upstream commit: `7399e7620039c0dceb1892f12037fc5c3dafa1b4` on branch `cursor/finite-state-accelerator-spec-9024`, which is the head of open pull request 2 against `main`.
- What that commit contains: `README.md` (still the one-paragraph root description on that branch), `docs/CORE_CIRCUIT.md`, `docs/LANGUAGE_SCOPE.md`, `docs/CONSUMERS.md`, `docs/RELATED_HARDWARE.md`. Documentation only. The core-circuit note says no program is specified there.
- What this copy took from it: each map carries a level tag (`regular` on the Mealy machine, `context-free` on the pushdown machine); a trap records `offset`; the parity table steps `110` to `100`; the AND fold's answer is the state after the stream, and the empty stream stays at `1`. Context-sensitive and recursively enumerable remain host-only refusals. Boolean gates beyond NOT's shape and this fold are regular tables of the same kind and are not a separate tier.
- Boundary: `docs/CONSUMERS.md` in that commit says the consumer must not contain the transducer engine, and that pure-symbolic-lm should import a released transcriptor later. The owner reversed that boundary. This directory is a vendored duplicate, and for pure-symbolic-lm it is the runtime source of truth. The same files are mirrored upstream under `src/transcriptor/` so the substrate repository has the code too. `pslm/core` still does not call it.
