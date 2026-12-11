# pure-symbolic-lm

A pure symbolic language model. The core has no learned parameters. Letters, phoneme rules, morphology, a phrasebook, definitions, short descriptions, and a ConceptNet-style graph are explicit data. The same input produces the same canonical JSON, and every answer carries the rule, entry, or edge that fired. If nothing fires, the output is the string `unknown`.

## One command

```bash
python3 scripts/run_all.py
```

That builds `data/stack/` if it is missing, runs the tests, and appends a benchmark run. On a Raspberry Pi, after the stack is present:

```bash
scripts/bench_platform.sh raspberry-pi
```

The device tag is stored on every result row together with `platform.machine()`, the CPU model, and peak RSS. This repository's CI rows use `x86-cpu` and `arm-cpu`. CUDA and ROCm run only via `workflow_dispatch` on self-hosted runners labeled `cuda` and `rocm`; push and pull-request jobs record that those devices were skipped.

## Try it: pronounce a word and see the rules

```bash
pip install "pslm @ git+https://github.com/arccoxx/pure-symbolic-lm"
pslm-say phone make read
```

```
phone  ->  F W AH N
  ph   ->  F        nrl:P:0    [PH]=/F/
  one  ->  W AH N   nrl:O:5    [ONE]=/W AH N/
  Other readings the rules allow: P HH W AH N

make  ->  M EY K
  m  ->  M          nrl:M:1    [M]=/M/
  a  ->  EY         nrl:A:14   :[A]^+ =/EY/
  k  ->  K          nrl:K:1    [K]=/K/
  e  ->  (silent)   nrl:E:0    #:[E] =/ /
  Other readings the rules allow: M AE K

read  ->  unknown
  This spelling has more than one listed pronunciation, so the core does not choose:
    R EH D
    R IY D
```

Each line is one rule: the letters it consumed, the sounds it produced, its id, and its text. `phone` is wrong, and the trace shows why: the whole-word rule for `one` fired inside it. The core is right on about 30% of dictionary words ([docs/G2P_V3.md](docs/G2P_V3.md)); this command is for seeing the mistakes, not hiding them. From a checkout, `python3 -m pslm.say WORD` does the same. `--json` prints one object per word.

## Word order

`pslm/order` puts a scrambled phrase back in order with one counted table of which word follows which, and an exact search. On 1,423 held-out phrases of 3 to 8 words it recovers 26.0% exactly (95% interval 23.8% to 28.3%); chance is 5.2%. See [docs/ORDER_V1.md](docs/ORDER_V1.md), or run `python3 -m pslm.bench.order_v1` from a checkout.

## Reference sources

`pslm.refs` reads any number of dictionaries, thesauri, example sets, idiom lists and phrase books through one registry (`data/refs/registry.json`). With Webster 1913, Open English WordNet, the Moby Thesaurus and the MAGPIE idiom list added, word-order recovery goes from 26.0% to 42.9% on the same held-out phrases. Two dictionaries beat either one, the thesaurus adds a small real gain, and the idiom list changes nothing on this test. See [docs/REFS.md](docs/REFS.md).

## Word order: ceiling and Bayesian mixture

A three-word model with Bayesian back-off (`pslm/order/trigram.py`) lifts word-order recovery to 46.4%, count-based word neighbours take it to 47.6%, and word classes found by clustering those counts take it to 50.5%. Adding English Wiktionary gives 51.7%, which is not a clear gain overall. An oracle that has seen the answers shows a two-word table cannot pass 67.7% on this test, and a three-word model can reach 94.7%, so the remaining gap is generalisation, not capacity. See [docs/ORDER_V3.md](docs/ORDER_V3.md).

## Definition to word

Given a WordNet definition it has never read, the model names the right word first about 26% of the time out of 3,015 candidates, and has it in the top ten 59% of the time. It knows each word only from Webster 1913 and Wiktionary, and it only counts shared words. Two dictionaries beat either one. See [docs/DEFINE_V1.md](docs/DEFINE_V1.md).

## Writing text

`pslm/lm` is a counted next-word model that scores and generates text. On held-out text it is choosing between about 150 equally likely words for definitions and about 410 for ordinary sentences (word frequency alone: 543 and 1,459). It writes plausible short dictionary definitions and drifts on long ones; 42% of its samples are a training clause copied whole. See [docs/LM_V1.md](docs/LM_V1.md).

## Grammar by induction

With no rule written by hand, word clusters found from context counts match the treebank's parts of speech for 74.8% of words (a supervised word-by-word lookup gets 79.7%). A rule-free bracketing parser beats random trees (F1 0.226 against 0.173) and loses to always grouping from the right (0.324). See [docs/GRAMMAR_V1.md](docs/GRAMMAR_V1.md).

## Layout

| path | role |
| --- | --- |
| `pslm/core/` | Frozen core. Pure Python. No torch, NumPy, or device strings. |
| `pslm/settings.py` | `neural_layer_enabled` defaults to false. The core does not import it. |
| `pslm/api.py` | Calls the core. Imports `pslm.neural` only when the flag is on. |
| `pslm/neural/` | Optional substrates: `time_neurons`, `continuum`, `hyperfields`. |
| `pslm/baselines/mlp.py` | Mandatory MLP baseline. Not in the substrate registry. |
| `pslm/baselines/transformer.py` | Tiny transformer trained on the train split when torch imports. |
| `pslm/hal/` | Torch CUDA/ROCm/CPU detection, NumPy fallback. Used by neural code, baselines, and the harness. |
| `data/stack/` | Pruned knowledge under 10 MB, with `manifest.json` checksums. |
| `data/heldout/` | v1 questions (NRL gold, kept) and v2 (CMUdict gold). Each has a sha256 checked by a test. |
| `benchmarks/results.jsonl` | Append-only benchmark log. |
| `data/heldout/g2p_v3.jsonl` | 5,000-word spelling-to-sound set (CMUdict gold). The headline benchmark. |
| `benchmarks/g2p_v3_results.jsonl` | Append-only log for that set. |
| `pslm/baselines/aligned_backoff.py` | Learned table-lookup baseline for spelling-to-sound. |
| `benchmarks/size_measurements.jsonl` | The size-check log. Do not edit existing lines. |

## Core layers

1. Letters. Each input character is a trace step.
2. Phonemes. Naval Research Laboratory letter-to-sound rules (Elovitz et al., 1976), 329 rules, from `eng_to_ipa.json`.
3. Words. Prefixes `un re dis non pre mis` and suffixes `ness less ing ed ly er est s` over `morph_roots.txt`.
4. Phrasebook. Exact casefolded lookup of `phrasebook.jsonl`.
5. Encyclopedia. Webster 1913 defn-ish glosses for FrequencyWords 2018 top-5k headwords that matched, plus English Wikipedia short descriptions for that same list.
6. Ontology. ConceptNet 5.7 edges whose relation is `IsA`, `PartOf`, `UsedFor`, or `RelatedTo`, both endpoints in the top 5k, stored as an interned string table plus integer triples.

`stack_bytes` in `data/stack/manifest.json` is the benchmark's stack-size metric (the sum of those files, not `manifest.json` itself). Raw ConceptNet, the full Webster file, and Wiktextract are not in git. `scripts/build_pruned_stack.py` rebuilds the stack into the cache directory.

Corrections are new lines in `data/stack/corrections.jsonl`. Lookup keeps the last record for a key. Old lines stay.

## Trace format

`Engine.answer(task, text)` returns JSON with sorted keys:

```json
{"input":"cat","output":"K AE T","status":"ok","task":"spelling-to-sound","trace":[{"detail":"letter:c","id":"letter:0","layer":"letter"},{"detail":"[C]=/K/","id":"nrl:C:11","layer":"phoneme"}]}
```

`status` is `ok`, `unknown`, or `contradiction`. `output` is `unknown` when no rule matches, when a spelling has two pronunciations (the trace lists both), or when an injected ontology cycle or contradict record is present (status `contradiction`, and the trace lists both edges). A typo affix such as `happyness` is `unknown`; it is not parsed as `happy+ness`. With the neural flag on, the API returns that object unchanged under `core`, plus a `neural` object. The core object is byte-identical to a flag-off call. A neural ranker leaves an `unknown` or `contradiction` answer in place and lists the candidates only in the trace.

## Neural flag

`Settings.neural_layer_enabled` defaults to false. Substrates, in the order they were specified:

| name | what runs here |
| --- | --- |
| `time_neurons` | Local spike-train wave. Peaks on the wave are the neurons. `timemachines` is imported only if it is installed; it is not required. |
| `continuum` | Heat-kernel integral operator with trapezoid weights. `continuum-matrix` has a README and no library API, so this is the local kernel. |
| `hyperfields` | Seeded bipolar hypervectors, bind of trace tokens. No upstream package was available. |
| `transformer` | One attention block over the spelling and the candidate pronunciation. It may change the answer only when two NRL rules consume the same span. A single winning rule, including `tough`, is left as the core said it. |

The MLP cannot be selected as a substrate. A test checks that. It remains runnable as a historical baseline (`pslm/baselines/mlp.py`). New head-to-head numbers use the cybernetic core as the comparison beside symbolic. Older MLP rows stay in `benchmarks/results.jsonl`.

## Cybernetic core

`Settings.cybernetic_enabled` and `Settings.reservoir_enabled` default to false. Both select the reservoir core. `Settings.cybernetic_v1_enabled` defaults to false and selects the historical explicit rule table. With every flag off, `answer` is the frozen core, byte for byte. The core object nested under `core` stays byte-identical when a flag is on.

The forward mode is an integer echo-state reservoir: a fixed random dynamical substrate, sha256-serialized, never updated, with only the readout trained. The readout is fit by the residual self-supervised loop on stack sequences. It is used for spelling-to-sound when it does not abstain. Homographs and contradictions stay `unknown` with their trace. Other tasks stay with the symbolic core. See [docs/RESERVOIR_CORE.md](docs/RESERVOIR_CORE.md).

A second substrate, `pslm/reservoir/substrate_v2.py`, fixes two faults measured in the first: the first never forgets its starting state, and it has no numeric input. Version 2 scores 0.912 on a waveform task in `arccoxx/continuum-synth` where version 1 scores chance (0.250), and 0.003 on spelling where version 1 scores 0.049. Both numbers and the reason for the second are at the end of [docs/RESERVOIR_CORE.md](docs/RESERVOIR_CORE.md).

Benchmark mode `cybernetic` is an alias of `cybernetic_reservoir`. Mode `cybernetic_v1` is the explicit table. Rows labelled `cybernetic` at or before 2026-12-08T20:43:43Z are that explicit table and were not relabelled.

## Hybridization matrix

`pslm/hybrid_matrix.py` scores every shipped mode through one interface: symbolic, the historical MLP, the tiny transformer, `cybernetic_v1`, `cybernetic_reservoir`, self-supervised, time neurons, continuum, hyperfields, the tie router, and retrieval. Where more than one combination is reasonable, abstain, confidence, defer, and replace are separate modes. The meta-router is one more scored mode. Its table is fit on `data/train` only. `Settings.hybrid_matrix_enabled` defaults to false. With the flag off, `answer` does not import the matrix and the bytes match the frozen core. See [docs/HYBRID_USAGE.md](docs/HYBRID_USAGE.md).

The historical fitter reads only `data/train/cybernetic_train.jsonl`. Its manifest records the sha256 and the provenance: it is `train_v2.jsonl` with any key that also appears in held-out v1, held-out v2, or the stress set removed. The fitter predicts from the self-model, runs the live table, and keeps a rule change only when the integer token-edit residual against gold on that training split strictly falls. The audit is append-only (`data/cybernetic/tables.jsonl`). Search stops at a fixed point (an epoch with no accepted change, and the self-model matches the live table on the training probe) or with status `budget_exhausted`.

## Math layer

`Settings.math_layer_enabled` defaults to false. With the flag off, results have no `audit` key. With the flag on, every answer gains an audit step naming the lowest Chomsky tier among the recognizers in `data/math/grammars/` that accept the input, and which grammar accepted it.

That label is relative to the loaded library. A single finite string is trivially regular, so a tier is not a claim about an infinite language. Recursively enumerable membership is only semi-decidable: a Turing machine that does not accept inside its step budget returns `unknown`, not reject.

Ordinals below epsilon_0 live in `pslm/math/ordinals.py`. The Cantor normal form cases are the rules in `data/math/ordinal_rules.json`. `epsilon_0` and anything built from it is `unknown`.

These substrates rank the core's alternative rule candidates. They cannot emit a string that is not in that list. On the v2 spelling set the ranker is slightly worse than taking the first matching rule.

## Benchmarks

**Spelling-to-sound on 5,000 CMUdict words: 0.790 exact** for the weighted transducer learned by counting (`pslm/g2p/joint.py`; 95% interval 0.778 to 0.801; 0.876 on common words). The hand-written 1976 rules in the frozen core get 0.299, and a back-off lookup table gets 0.680, on the same words. None of the three is a neural network. The set, the scoring, and the full table are in [docs/G2P_V3.md](docs/G2P_V3.md); run it with `python3 -m pslm.bench.g2p_v3`. The 0.852 figure below is from the 54-item held-out v2, where 30 items are lookups and the 24 spelling words are short and common. Do not quote it as accuracy.

Held-out v1 (sha256 `7c5e5ceabe2aa215d84f094bddf65134a9c81a9452cfa444561f5e9d857843d2`) used NRL's own pronunciation as gold. Those benchmark rows are superseded by a new log record and are not edited. Held-out v2 (sha256 `1d4003fe0ce6a1308bb52237ed39daae7d049fd8637958d85cfb14d1aeceb275`) uses CMUdict, mapped in `data/phoneme_map.json`. The adversarial set is `data/stress/stress.jsonl` (sha256 `f6d9e2edffb29d955fd4db116b9c851649df38fcdfad6ead23d946545374b26c`); see [STRESS_TEST.md](STRESS_TEST.md).

Each result row stores UTC time, commit, hardware, backend (`cpu`, `cuda`, or `rocm` when `torch.version.hip` is set), learned parameter count, symbolic counts, stack bytes, peak RSS, latency p50/p95, tokens per second, accuracy, and accuracy minus the MLP. A token is one whitespace-separated piece of the output.

`benchmarks/results.jsonl` only grows. `python3 -m pslm.bench --check-prefix` fails if the file no longer starts with the `HEAD` version, and it fails if `size_measurements.jsonl` differs from `HEAD`.

CI (`.github/workflows/ci.yml`) runs the tests and the benchmark on `ubuntu-latest` and `ubuntu-24.04-arm`. It uploads the appended log as an artifact. CI never commits or pushes. Results reach `main` by a deliberate commit. The `benchmark-log` branch is an archive from an earlier CI step that pushed there; that step was removed because its push was rejected on every run after the first, and the branch is no longer updated.

The tiny transformer is trained for 8 steps from seed 0 when torch is installed. DistilGPT2 is not downloaded; the row records that the pretrained baseline was skipped unless you install `transformers` and opt in. The MLP always runs.

## Size check

Measured public-source sizes, and why the unpruned encyclopedia is not 1 MB, are in [SIZE_ESTIMATE.md](SIZE_ESTIMATE.md). The line already in `benchmarks/size_measurements.jsonl` is the record of that run.

## Licenses of the stack

Webster 1913 via Project Gutenberg is public domain. ConceptNet 5.7 edges and Wikipedia short descriptions are CC BY-SA. The NRL rule file is attributed to the Elovitz 1976 rules via `greg-kennedy/p5-NRL-TextToPhoneme`. The phrasebook lines and morphology roots were written for this repository.

## Vendored transcriptor

This repository stands on its own. It has no external dependency on a transcriptor package, installed or networked. The runtime source of truth is the vendored copy in `vendor/transcriptor/` (pure Python, standard library only). `pslm/core` does not call it. An import check in `tests/test_vendor_transcriptor.py` confirms the package loads and that core answers stay byte-identical.

`docs/TRANSCRIPTOR.md` is the cross-reference: the transcriptor is the substrate (a finite transducer between symbol systems) and pure-symbolic-lm is a consumer that has not wired that substrate into the engine.

Upstream is https://github.com/arccoxx/transcriptor. `vendor/transcriptor/UPSTREAM.md` records each upstream commit the spec was taken from. The first record is a README and no library. The second record is the architecture, Chomsky, Kolmogorov, and prior-art notes on branch `cursor/transcriptor-concept-docs-9024`. The vendored machine follows those notes: a Mealy table, a trace, and the string `unknown` when a symbol is outside the alphabet, a row is missing, or two rows disagree. A later consumer note on upstream pull request 2 says the engine should live only in the transcriptor repository. That boundary is reversed here: this copy is what runs. Sync is append-only on the record file: absorb a later upstream commit by appending a new record (the old sha stays), update the vendored tree in a new commit, and open a matching pull request upstream. This repository runs the vendored bytes either way.

## Side work: `side/`

Kept apart from everything above; `pslm` does not depend on it. Four stand-alone libraries (models from the work of Solomonoff, Kolmogorov, Shannon and the 1956 Dartmouth group), each with its own report, examples and tests, plus two experiments: a Solomonoff-style mixture over this repository's next-word predictors, and a comparison of sine waves, spike trains and ReLU as the only nonlinearity. All four install together with `pip install -e side` and are reachable through one import, `import ai_origins`. Start at [side/README.md](side/README.md).
