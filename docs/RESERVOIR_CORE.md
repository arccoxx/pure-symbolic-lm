# Reservoir core

Dated 2026-12-08. This file describes the implementation in `pslm/reservoir/`. It does not replace `docs/CYBERNETIC_CORE.md`. The discrete core from that design stays runnable.

## Principle

Do not instantiate a neural network structure and then train it. Derive whatever mapping appears by minimizing error on a substrate whose internal wiring was not designed.

The substrate is a fixed random dynamical system. Its recurrent weights and input weights are drawn once from a deterministic integer PRNG, serialized, hashed, and never updated. The only trained object is the readout. Training uses the residual between the predicted next symbol and the actual next symbol, and it reuses the acceptance rule in `pslm.selfsup`: a candidate is kept only when the non-negative residual falls. An emergent map from context to symbol is a byproduct of that minimization. It is not an architectural choice of layers, heads, or learned recurrent weights.

## What is fixed, and what is trained

Fixed, generated from hyperparameters, then frozen:

- Reservoir size (number of units).
- Density, as a rational `density_num/density_den`. An edge exists when the PRNG residue falls in that fraction.
- Spectral radius, as a rational `radius_num/radius_den` strictly below 1.
- Seed, a non-negative integer.

Those four are the chosen hyperparameters. They are logged on every benchmark row. The headline row was fixed in `pslm/reservoir/substrate.py` as `SWEEP[0]` before any held-out number from this core was computed. Later sweep rows are reported. A higher score does not replace the headline.

Constants of the map, not sweep knobs and not trained:

- Scale `256`. State coordinates live in `[-256, 256]`.
- Leak `1/2`, integer floor division.
- Input dimension `16`, with a 4-hot FNV-1a code of the current symbol.
- Observation width `max(4, size // 4)`.

The canonical byte string of the generated edges is `Reservoir.canonical_bytes()`. Its sha256 is the reservoir identity. Rebuilding from the same hyperparameters reproduces those bytes. Training does not write into them. A test compares the bytes before and after `fit_reservoir`.

Trained:

- The readout table only. Each entry is a discrete choice `(task, observation, current symbol) -> next symbol`. `learned_parameters` counts those entries. `learned_float_parameters` is 0. `reservoir_units` is reported separately and is not part of the learned count.

## Why this is not a hand-designed network

The map is an echo-state reservoir (Jaeger 2001): `x(t+1) = f(W x(t) + W_in u(t))`, with `W` and `W_in` random and fixed, and only the readout trained. Nothing in `W` is a layer stack, an attention head, a convolution, or a rule template. The edges are the PRNG stream for the seed. The same seed on x86 and on ARM yields the same edges because the generator is SplitMix64 on 64-bit integers (add the golden-ratio constant, then Stafford's mix) and every later operation is integer arithmetic. There is no float reduction and no NumPy.

The spectral-radius bound does not call an eigenvalue routine. Gershgorin's theorem says the spectral radius of the integer weight matrix is at most the maximum absolute row sum. Dividing each row by that sum, then by `radius_den/radius_num`, puts the bound strictly under 1. The nonlinearity `f` is saturation into the fixed-point box, then the leak. Both are integer. They are constants of this map, not a selected activation architecture.

The observation fed to the readout is a sign fold of the whole state: a positive unit and a negative unit flip different bits, a zero unit flips none, and the bit index is `index mod width`. Width is derived from size. The fold is not trained, and error is not allowed to add, delete, or reweight reservoir edges. The readout's table is the only place a miss can change a stored choice.

Inputs are symbols the stack already uses: letters, the `|` boundary, phoneme tokens, morpheme pieces, phrase words, ontology strings. The symbol is hashed into the fixed input code. The hash is not a learned embedding.

## Readout and the self-supervised loop

`pslm/reservoir/session.py` drives the frozen reservoir over `Corpus.training_stream()` and calls `pslm.selfsup.fit.fit_stream`. The stream is the stack sequences from `pslm.selfsup.corpus`: frequency words, NRL pronunciations of those words, morphology, the phrasebook, and a deterministic ontology sample. It does not read `data/train/*.jsonl` gold. Held-out v2 and the stress file are removed by sha256 of the lowercased input before the reserve split. The witness reserve (hash bucket mod 5) is drawn into `data/self_supervised/witness_ledger.jsonl` and is not fitted. A sha in that ledger stays retired. Reading the witness container during a fit raises. Replacing the witness rows and fitting again leaves the readout bytes unchanged, and leaves the reservoir bytes unchanged.

The probe inside the fit is the unambiguous training contexts from that same stream, not the witness set and not the held-out file. Halt is `fixed_point` or `budget_exhausted`, the same statuses as the self-supervised mode.

## How the readout meets the symbolic core

`pslm/reservoir/combine.py` applies the following rules, in order. The frozen engine is always computed first.

1. Status `contradiction` is returned unchanged. The readout is not called.
2. Spelling-to-sound for a homograph with two or more readings is returned unchanged: output `unknown`, status `unknown`, trace listing both readings. The readout is not called.
3. Unambiguous spelling-to-sound uses the readout when the readout emits a symbol string. That is the task the v1 cybernetic core answered with its own table. If the readout abstains, the symbolic answer is kept, certain or `unknown`.
4. On every other task, a certain symbolic answer (`status` `ok`, output not `unknown`) is kept. The readout does not override it.
5. On word-composition, phrasebook, and ontology, a symbolic abstention may be filled by a committed readout. Define and describe stay with the symbolic core. A readout abstention leaves `unknown` in place.

`Settings.reservoir_enabled` defaults to false. `PSLM_RESERVOIR` defaults off. With the flag off, `answer` returns the engine object and does not import `pslm.reservoir`. `pslm/core` does not import `pslm.reservoir`, `pslm.selfsup`, or `pslm.neural`. If both `reservoir_enabled` and `cybernetic_enabled` are set, the reservoir path is the one that runs. The v1 path remains the one that runs when only `cybernetic_enabled` is set.

The benchmark mode `cybernetic_reservoir` scores this combination on held-out v2. It is not a copy of the symbolic row unless the readout abstains. `readout_committed` counts held-out items whose trace contains a readout step.

## Explicit architectures stay as baselines

These stay implemented, runnable, and scored. They are naive baselines. The reservoir does not replace them and does not edit their old log rows.

| name | what it is | benchmark label |
| --- | --- | --- |
| Symbolic core | Frozen rules, morphology, phrasebook, ontology. Learned parameters 0. | `symbolic` |
| Discrete cybernetic core | Reified NRL table, priority and guards, residual edits. Class `CyberneticCore`. | `cybernetic`. Alias `cybernetic_v1` (`CyberneticV1` is the same class; `--mode cybernetic_v1` runs the same scorer). Old rows keep `cybernetic`. |
| MLP | `pslm/baselines/mlp.py`. Mandatory baseline. Refused as a substrate. | `mlp` |
| Tiny transformer | `pslm/baselines/transformer.py`. One torch encoder when torch imports; otherwise the row is skipped. | `tiny_transformer` |
| Self-supervised table | Next-symbol counts, no reservoir. | `self_supervised` |

MLP and the tiny transformer report whether the process imported torch or used the NumPy fallback. That string is on the benchmark row's `backend` field and in the reservoir section of `BENCHMARKS.md`. DistilGPT2 is not downloaded.

## References

Jaeger, H. (2001). The "echo state" approach to analysing and training recurrent neural networks. GMD Report 148. German National Research Center for Information Technology.

Gershgorin, S. (1931). Über die Abgrenzung der Eigenwerte einer Matrix. *Izvestija Akademii Nauk SSSR, Serija Matematika*, 7(3), 749–754.
