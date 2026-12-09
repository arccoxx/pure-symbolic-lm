# Reservoir core

The cybernetic mode no longer builds a network by hand. A fixed random dynamical system is generated, frozen, and left alone. The only trained object is a readout. Any structure that shows up in the answers is a byproduct of minimizing next-symbol error on that readout, not an architectural drawing.

`cybernetic` is an alias of `cybernetic_reservoir`. `cybernetic_v1` is the older explicit rule table, still runnable. Rows in `benchmarks/results.jsonl` labelled `cybernetic` at or before 2026-12-08T20:43:43Z are that older table. They were not rewritten. Later `cybernetic` rows are the alias.

## What is fixed

The substrate is an integer echo-state map.

- State: one integer per unit, clipped to `[-clip, clip]`.
- Recurrent weights: sparse ternary values in `{+1, -1}`. Each unit has `degree` incoming edges. `degree` is `max(1, size * density_millis / 1000)`, capped at `size - 1`. Columns and signs come from xorshift64* (Vigna 2014), seeded by the spec. No edge is chosen because of a letter or a phoneme.
- Input weights: the same generator, reseeded by `sha256("pslm.reservoir.input\\0" + symbol)` mixed with the reservoir seed. A symbol is just a string from the stack sequence. The input cache is a memo of that function. It is not part of the serialized substrate and it is not trained.
- Bias: the scalar `2**gain_shift`, added on every unit. One hyperparameter, identical for every unit.
- Leak: `leak_num / leak_den`. The primary spec is `0/1`, so the previous state enters the next state only through the recurrent sum. That is the non-leaky form. Division, when the leak denominator is greater than one, truncates toward zero.
- Bound: the sum is folded into `[-clip, clip]` by modulo `2*clip+1`, centered. A spec with `degree >= 2**gain_shift` is refused. The logged spectral ratio is `degree / 2**gain_shift`, the maximum absolute recurrent row sum over that fixed-point unit. The update does not divide by the unit. That division was tried and it mapped every trajectory to the zero state, so there was no dynamics left to read. The fold is the integer nonlinearity in its place.
- Code: `code_bits` dense random sign patterns, one sign per unit. A code as sparse as the recurrent degree mapped different states to the same bucket. The signs are still drawn from the PRNG and then frozen.

Generation order is fixed: recurrent rows in unit order, then projection rows. Serialization is magic `RSR1`, little-endian header, then those rows. `sha256` of those bytes identifies the substrate. x86 and ARM CPython execute the same integer operations, so the bytes match. There is no libm and no NumPy in this package.

The substrate object reports `learned_parameters() == 0`. Fitting checks the bytes before and after and raises if they differ.

## What is trained

The readout is a discrete map `(task, code, current symbol) -> next symbol`.

Contexts are produced by driving the frozen reservoir with a stack sequence. Candidates and the acceptance test are `pslm.selfsup.fit.fit_stream`. The signed residual is the one in `pslm.selfsup.residual`: 0 on a hit, otherwise ±1. The fitting statistic is the sum of absolute values, which is the number of misses. A change is kept only when that sum falls. Halt is `fixed_point` when an epoch accepts nothing and the unambiguous training probe matches, or `budget_exhausted` otherwise.

Learned parameters, in the benchmark row, are the number of readout cells. Reservoir units and the count of frozen recurrent and projection weights are separate fields. Learned float parameters are 0.

Training streams are the self-supervised stack sequences. Held-out v2 and the stress file are removed by sha256 of the input before the reserve split. The witness reserve is the same ledger (`data/self_supervised/witness_ledger.jsonl`): never fitted, retired shas are not recycled. A witness read during fitting raises. Mutating the witness container does not change readout bytes.

## How an answer is combined

The symbolic result is not mutated. When the reservoir flag is on, that result is nested under `core`.

1. Status `contradiction` is unchanged.
2. A homograph (two or more stored readings) stays `unknown`. The trace still lists every reading.
3. On `spelling-to-sound`, if the input is not a homograph and the readout emits a string other than `unknown`, that string is the output. Letter steps from the symbolic trace are kept, and one `reservoir` step is appended per token. If the readout abstains, the symbolic answer stands: a certain NRL reading, or `unknown` when no rule fired.
4. Every other task stays with the symbolic core. A next-symbol guess is not a witnessed phrase, parse, or edge.

`Settings.cybernetic_enabled` and `Settings.reservoir_enabled` both select this path. `Settings.cybernetic_v1_enabled` selects the historical table instead. If a reservoir flag and the v1 flag are both set, the reservoir path is the one that answers. All three flags default off. With them off, `answer` returns the frozen engine object unchanged.

The API loads `data/reservoir/readouts.jsonl` when that file exists (last line wins) and regenerates the substrate from the logged hyperparameters, checking the sha256. The benchmark refits from the seed and the stack; it does not need that file. `PSLM_RESERVOIR_ARTIFACT` overrides the path.

## Hyperparameters

Chosen before held-out measurement and locked in `pslm/reservoir/spec.py`. The sweep is reported in full.

| knob | primary | sweep |
| --- | --- | --- |
| size | 48 | 48, 32, 48, 64 |
| seed | 0 | 0, 0, 1, 2 |
| density_millis | 100 | same on every row |
| leak | 0/1 | same |
| gain_shift | 3 | same |
| code_bits | 10 | same |
| clip | 127 | same |
| input_gain | 8 | same |

Modes: `cybernetic_reservoir` (size 48, seed 0), `cybernetic_reservoir_n32_s0`, `cybernetic_reservoir_n48_s1`, `cybernetic_reservoir_n64_s2`. `cybernetic` copies the primary row.

## Relation to the explicit core

`docs/CYBERNETIC_CORE.md` specifies a self-model that edits a reified transducer. That program was built, and it is `cybernetic_v1`: the NRL table is data, and a residual on gold pronunciations accepts a guard, a priority move, or an enable bit. The wiring of that table was designed. This reservoir does not edit it and does not invent a replacement graph. The shared piece is the halt idea already used by the self-supervised loop: stop when the trained object stops changing and the probe matches, otherwise stop at a budget and say so.

## What this does not claim

The reservoir is not a hypercomputer and it is not a Gödel machine. Agreement with a finite probe is agreement with that probe. The modular bound is the clip, not an oracle. If the held-out score loses to the symbolic core, the benchmark section says that in those words.

## 2026-12-08 merge with the earlier reservoir

PR #10 merged another integer reservoir first (commit `9aa64eb`, annotated tag `pre-merge-2026-12-08-reservoir` at `678830d`). That tag was not moved. Its benchmark block is `2026-12-08T23:17:53Z` and stays in `benchmarks/results.jsonl` ahead of this branch's `2026-12-08T23:18:37Z` block. In the earlier block, mode `cybernetic` is the explicit table (exact 0.833), and `cybernetic_reservoir` is that other readout (exact 0.519 on the headline row). Those lines were not rewritten. From this merge, `cybernetic` aliases the reservoir in this document.

## Version 2 substrate (2026-12-09)

`pslm/reservoir/substrate_v2.py` is a second substrate. Version 1 above is unchanged, and its logged rows still reproduce.

Why it exists: version 1 never forgets its starting state. Two runs from different states, fed the same input, still differ in 47 of 48 units after 1,000 steps. Version 1 wraps a unit back into range modulo 255, which keeps differences at full size, and it hashes every input symbol to unrelated weights, so a signal level has no numeric meaning.

What version 2 changes:

- A unit is clamped to `[-4096, 4096]`. The recurrent sum is scaled by `gain_num / 2**gain_shift` first, and a spec is refused unless `degree * gain_num < 2**gain_shift`. With the precommitted settings that is 28 < 32.
- `step_value(state, value)` drives every unit in proportion to an integer in `[-4096, 4096]`. `step(state, symbol)` still hashes a symbol, which is right for letters.
- Arithmetic is still integer only.

Measured:

| check | version 1 | version 2 |
| --- | --- | --- |
| two starts, same input, after 200 steps | 40 or more of 48 units differ | largest difference is 2 counts in 4096 or less |
| waveform classification in `continuum-synth`, five seeds, chance 0.250 | 0.250 | 0.912 |
| 5,000-word spelling (`docs/G2P_V3.md`) | 0.049 | 0.003 |

The waveform test lives in `arccoxx/continuum-synth` (`docs/RESERVOIR_LINK.md`), which imports this package at a pinned commit. Version 2's settings (`COMMON_V2` in `pslm/reservoir/spec.py`) were chosen on development seeds 100 to 102 of that task from a grid of 54. The five reported seeds and the spelling set were not used.

Version 2 is worse on spelling, and that is a result, not an oversight. The spelling mode does not read the state directly. It reads a 10-bit sign code of the state and looks that code up in an exact-match table. On 2,000 words version 1 produces 949 distinct codes and version 2 produces 177, so the table cannot tell word histories apart. Version 1's codes behave like a hash, which lets a table memorise. A state with fading memory needs a readout that uses the values, such as the linear readout the waveform test uses. That readout is the next thing to change for spelling.

`tests/test_reservoir_v2.py` covers determinism, the contraction bound, range, convergence of two starts on symbols and on values, the contrast with version 1, and that nearby values give nearby states.
