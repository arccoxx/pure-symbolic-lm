# Transcriptor

The transcriptor is the substrate. pure-symbolic-lm is a consumer.

The substrate is a circuit that maps one discrete symbol system onto another: a deterministic transducer over finite alphabets. Text, in that sense, is a transformation between symbol systems. This repository does not import the substrate from the network and does not depend on a separately installed package.

## Vendoring

The runtime source of truth is `vendor/transcriptor/`. Upstream is https://github.com/arccoxx/transcriptor. `vendor/transcriptor/UPSTREAM.md` records the upstream commit the spec was taken from, the date, and what that commit actually contained.

As of the recorded commit (`3c14215430b5f9caa482809f49ec82e5ebdc62ee`), upstream has `README.md` and no implementation. The design notes `docs/ARCHITECTURE.md`, `PRIOR_ART.md`, `CHOMSKY.md`, `KOLMOGOROV.md`, `CORE_CIRCUIT.md`, `LANGUAGE_SCOPE.md`, and `CONSUMERS.md` were not on any branch or pull request. The vendored core was written from the README and from the behavioral spec, and the policy is to mirror that code back upstream.

`pslm/core` does not call the transducer. `tests/test_vendor_transcriptor.py` imports the package and checks that a core answer is byte-identical before and after that import.

## What the vendored core implements

- Finite alphabets of any size, including empty and singleton. Symbol names are interned: the same name is the same object.
- Total deterministic Mealy tables. A row is state × input symbol → next state × output string. The output string is a sequence of output symbols and may be empty. A string is one symbol, not a sequence of characters.
- Canonical encoding `TTR1` (big-endian bytes, documented in `vendor/transcriptor/table.py`) and the same bits, most-significant bit first. Insertion order does not change the bytes.
- Composition. `compose(outer, inner)` is one finite table for outer ∘ inner. Its output on every input equals running inner, then outer. The result stays a Mealy transducer.
- Chomsky tiers, as an explicit registry. Regular (type-3) is the Mealy table. Context-free (type-2) is a pushdown interface plus one stack: real-time, deterministic, enough to transduce aⁿbⁿ. Context-sensitive (type-1) and recursively enumerable (type-0) are declared and raise `NotImplementedError`. They are not simulated by a smaller device.

## Sync

Append a new record to `vendor/transcriptor/UPSTREAM.md` when a later upstream commit is absorbed. Do not rewrite the older record. Mirror behavioral changes back upstream in a pull request. This repository runs the vendored bytes either way.
