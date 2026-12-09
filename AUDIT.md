# Audit

Status values are only `spec-only`, `code-written-untested`, `built-and-run-with-numbers`, or `merged-to-main`. Every row below was executed on CPU. Displayed 0.852 is 46/54 rounded; the unrounded exact score is 0.8518518518518519.

pure-symbolic-lm measurement commit: `351549df357e815b97d1b3d8c4130450e5f058b4` (already on `origin/main` when these commands ran). Torch `2.15.0+cpu` on CPU. NumPy fallback was not used.

- Tests: `python3 -m unittest discover -s tests -v`. 168 passed, 0 failed, 0 skipped. The size-codec test ran after `zstd` and `xz` were installed. CI installs them with `apt-get install zstd xz-utils` (x86 and ARM logs show `test_jsonl_accumulator_byte_count ... ok`).
- Full mode rerun: `python3 -m pslm.bench --append --device-tag x86-cpu --repeats 2`. UTC `2026-12-08T23:59:42Z`.
- Matrix rerun: `python3 -m pslm.hybrid_matrix --append --repeats 2 --device-tag x86-cpu`. UTC `2026-12-09T00:04:29Z`.

transcriptor was read and run locally, not pushed. Clone of `origin/main` `c4df9432079c96a0fc2cd0c053d52e036d1b22ea`.

- Tests: `PYTHONPATH=src python3 -m unittest discover -s tests -q`. 38 passed, 0 failed, 0 skipped, 10.445s.
- Benchmark: `PYTHONPATH=src python3 benchmarks/run_bench.py`. UTC `2026-12-09T00:07:58Z`. That write stayed in `/tmp/transcriptor`.

`orchestration.jsonl` and `ORCHESTRATION.md` were not on `origin/main` at `351549df357e815b97d1b3d8c4130450e5f058b4`. No rows were appended there.

| item | implementation path(s) | exact benchmark number(s) | commit SHA that produced the number | tests pass/fail | status |
| --- | --- | --- | --- | --- | --- |
| (a) four-tier Chomsky transducer and regular-tier optimality | pslm vendor `vendor/transcriptor/tiers.py`: regular and context-free run; context-sensitive and recursively enumerable raise `NotImplementedError` (tested, not a silent stub). pslm math recognizers `pslm/math/chomsky.py`. Full runners and the proof: transcriptor `src/transcriptor/table.py`, `stack.py`, `cyk.py`, `lba.py`, `tm.py`, `minimize.py`, `docs/OPTIMALITY.md` | pslm math tier accuracy 1.0 (13/13), p50 0.054 ms, p95 468.496 ms, utc `2026-12-08T23:59:42Z`. Transcriptor held-out exact 0.8518518518518519, partial 0.9496913580246913, p50 0.006577 ms. CYK n=24 accept, 37662.7 sym/s. CS grammar n=4 accept in 0.005337 s, space bound 12. TM budget 5 returns unknown; budget 80 returns accept, 2.401681e7 steps/s. k=26 reference 8738817 sym/s. Does not beat 0.852 | pslm math: `351549df357e815b97d1b3d8c4130450e5f058b4`. Transcriptor bench and tests: `c4df9432079c96a0fc2cd0c053d52e036d1b22ea` | pslm `tests/test_vendor_transcriptor.py` 38 ok and `tests/test_chomsky.py` 8 ok, inside 168 passed, 0 failed, 0 skipped. Transcriptor 38 passed, 0 failed, 0 skipped | merged-to-main |
| (b) cybernetic_reservoir | `pslm/reservoir/` (headline size 48, seed 0). `cybernetic` is an alias | exact 0.5740740740740741, partial 0.6064814814814815, spelling 0.041666666666666664, composition 1, phrasebook 1, ontology 1, learned readout 24392, table bytes 767137, stress 17/24 first `ough-2-through`, p50 4.233 ms, p95 10.328 ms, tok/s 258.7. Loses to symbolic 0.8518518518518519 / 0.9496913580246913. Sweep on the same commit: n32/s0 exact 0.5555555555555556, n48/s1 exact 0.5740740740740741, n64/s2 exact 0.5740740740740741 | `351549df357e815b97d1b3d8c4130450e5f058b4` | `tests/test_reservoir.py` 20 ok, inside 168 passed, 0 failed, 0 skipped | merged-to-main |
| (c) cybernetic_v1 | `pslm/core/cybernetic.py` (`CyberneticV1`) | exact 0.8333333333333334, partial 0.9450617283950616, spelling 0.625, other tasks 1, learned 0, fitted table 52694 bytes, halt `budget_exhausted`, stress 21/24 first `silent-3-honest` | `351549df357e815b97d1b3d8c4130450e5f058b4` | `tests/test_cybernetic.py` 16 ok, inside 168 passed, 0 failed, 0 skipped | merged-to-main |
| (d) MLP and tiny transformer | `pslm/baselines/mlp.py`, `pslm/baselines/transformer.py` | MLP exact 0.09259259259259259, partial 0.30030864197530865, 7605 parameters, stress 4/24. Tiny transformer exact 0.0, partial 0.025617283950617284, 45873 parameters, torch 2.15.0+cpu, stress 2/24. The zero is a completed training run, not a skipped import | `351549df357e815b97d1b3d8c4130450e5f058b4` | covered by `tests/test_honesty.py` 9 ok and `tests/test_symbolic.py` 15 ok, inside 168 passed, 0 failed, 0 skipped | merged-to-main |
| (e) hybridization matrix and meta-router | `pslm/hybrid_matrix.py`, `docs/HYBRID_USAGE.md` | symbolic exact 0.8518518518518519, partial 0.9496913580246913. meta-router exact 0.8333333333333334, partial 0.9450617283950616, learned 85174 (own table plus callees), table bytes 962352. Choices on 54 items: symbolic 30, cybernetic_v1 24. Does not beat 0.852. `symbolic+mlp:abstain` 0.7777777777777778, `symbolic+tiny_transformer:abstain` 0.7037037037037037, `symbolic+cybernetic_reservoir:defer` 0.8518518518518519, `symbolic+transformer` 0.8518518518518519 (1328 parameters), retrieval 0.35185185185185186 | `351549df357e815b97d1b3d8c4130450e5f058b4` | `tests/test_hybrid_matrix.py` 14 ok, inside 168 passed, 0 failed, 0 skipped | merged-to-main |
| (f) self-supervised mode and witness set | `pslm/selfsup/` | exact 0.14814814814814814, partial 0.18981481481481483, learned float parameters 0, fitted table 141516 bytes, halt `fixed_point`, stress first failure `homograph-1-lead`. Witness-untouched tests passed in the same suite | `351549df357e815b97d1b3d8c4130450e5f058b4` | `tests/test_self_supervised.py` 10 ok, including `test_fit_path_does_not_read_the_witness_container` and `test_fitted_table_is_invariant_when_witnesses_are_mutated`, inside 168 passed, 0 failed, 0 skipped | merged-to-main |
| (g) math layer | `pslm/math/chomsky.py`, `pslm/math/ordinals.py`, `data/math/` | tier accuracy 1.0 (13/13), learned 0, p50 0.054 ms, p95 468.496 ms. Ordinal cases are the rule table in `data/math/ordinal_rules.json`; `epsilon_0` stays unknown | `351549df357e815b97d1b3d8c4130450e5f058b4` | `tests/test_chomsky.py` 8 ok and `tests/test_ordinals.py` 6 ok, inside 168 passed, 0 failed, 0 skipped | merged-to-main |
| (h) transcriptor accelerator | `arccoxx/transcriptor` `src/transcriptor/` on main. Not vendored into pslm. PR #2 is merged | held-out exact 0.8518518518518519, partial 0.9496913580246913, same fraction as the symbolic rerun in that process. Tiny transformer in that process exact 0.0, 45873 parameters, torch 2.15.0+cpu. Does not beat 0.852 | `c4df9432079c96a0fc2cd0c053d52e036d1b22ea` | 38 passed, 0 failed, 0 skipped, 10.445s, command above | merged-to-main |

## Blockers

- GPU numbers were not run. CI jobs `cuda` and `rocm` are `workflow_dispatch` only, so push and pull-request runs skip them. CPU rows above are the measurements.
- `benchmark-log` is not an ancestor of `origin/main`. It is the CI side log (`Append benchmark results [skip ci]`), not an unfinished feature. It was not merged. Nothing was deleted.
- No other blocker. Torch imported. Held-out v2 was on disk. The zstd/xz skip is gone: both binaries are installed here, and CI installs them before the unit tests.

## Branch reachability

`git merge-base --is-ancestor <head> <main>` after `git fetch`. pure-symbolic-lm main is `351549df357e815b97d1b3d8c4130450e5f058b4`. transcriptor main is `c4df9432079c96a0fc2cd0c053d52e036d1b22ea`. This audit branch is not in the table; it is the branch that adds this file.

| repo | branch | head | ancestor of that repo's main |
| --- | --- | --- | --- |
| pure-symbolic-lm | `main` | `351549df357e815b97d1b3d8c4130450e5f058b4` | yes |
| pure-symbolic-lm | `cursor/hybrid-matrix-8926` | `a9944f5d6a1a28b40868fb5a8f6dfb794ef485dc` | yes |
| pure-symbolic-lm | `cursor/reservoir-core-cd20` | `724fb3362b1cc95ca639216b45724aee5f6ddee5` | yes |
| pure-symbolic-lm | `cursor/reservoir-core-5e62` | `678830d1050e86912768de50a48b0ed174787f69` | yes |
| pure-symbolic-lm | `cursor/cybernetic-math-layer-a6b5` | `7cbb15e5a4e39c0254aa713b195253a28632b3df` | yes |
| pure-symbolic-lm | `cursor/self-supervised-mode-963f` | `25840518dca264a2b05b5ff12d6785c6a344cb43` | yes |
| pure-symbolic-lm | `cursor/vendored-transcriptor-963f` | `e2edfb56f9d6d8a5863d8b461ad4d3ee64b74ae5` | yes |
| pure-symbolic-lm | `cursor/hybrid-router-logic-418c` | `a1d9d8087f0bd39c566f944e731dfa2f4dd44aae` | yes |
| pure-symbolic-lm | `cursor/refuse-ambiguous-readings-418c` | `ecece9f448cb5246dca27f5c8ad2fcd1e329e249` | yes |
| pure-symbolic-lm | `cursor/pure-symbolic-lm-418c` | `72717627d3e7000c72a83b4b268fd46b7bb58295` | yes |
| pure-symbolic-lm | `benchmark-log` | `bd7b2e455779c74d65bc7cd6212843101cf7df6e` | no |
| transcriptor | `main` | `c4df9432079c96a0fc2cd0c053d52e036d1b22ea` | yes |
| transcriptor | `cursor/finite-state-accelerator-spec-9024` | `4d3f64a0fca8adef08a0c1da2afa07cd11b1463f` | yes |
| transcriptor | `cursor/transcriptor-concept-docs-9024` | `674b1e5d228604f2d07781faf8f2963452ce3bed` | yes |

Hybrid-matrix reachability after the no-ff merge: `d701c450c00a86a9b71081da1fe42e423c6f8abf`, `e5eb5d97854b7463a72870f8882bc09280e7a873`, and `a9944f5d6a1a28b40868fb5a8f6dfb794ef485dc` are ancestors of `351549df357e815b97d1b3d8c4130450e5f058b4`. Tag `pre-merge-2026-12-08-hybrid-matrix` points at `a9944f5d6a1a28b40868fb5a8f6dfb794ef485dc`.
