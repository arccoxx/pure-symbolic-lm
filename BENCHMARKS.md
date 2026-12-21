# Benchmarks

Append-only. Each run adds lines to `benchmarks/results.jsonl` and this file is regenerated from that log.
CI runs the suite on every push. It does not commit back onto the pull-request branch (that would retrigger itself).
CI uploads the appended log as an artifact and does not commit it. Results reach `main` by a deliberate commit. The `benchmark-log` branch is an archive from an earlier CI step and is no longer updated. Local runs append on the working branch.
A Raspberry Pi is `scripts/bench_platform.sh raspberry-pi`. The device tag is recorded; this sandbox is not a Pi.

Symbolic parameters are rules, roots, phrases, definitions, descriptions, and edges. Learned parameters are MLP weights, transformer weights, or the small neural readout. The core's learned count is 0.
Rows whose `heldout_version` is missing or v1 used NRL's own pronunciation as gold. A supersede record explains that. v2 gold is CMUdict mapped onto the NRL alphabet (`data/phoneme_map.json`).
Exact accuracy is full-string match. Partial credit is 1 minus token edit distance over the longer string. `g2p sim` is that partial credit on spelling-to-sound only.
The neural layer ranks alternative rule candidates; it does not invent a pronunciation outside that list. `symbolic+transformer` re-ranks only a same-span rule tie and otherwise repeats the core. `torch_runtime` is torch's RSS with no stack loaded.
The MLP and tiny transformer emit task tokens (phonemes, morpheme pieces, or a train label). `retrieval` answers phrasebook and ontology from the same stack and uses the MLP for the other tasks.
DistilGPT2 is not downloaded.

| utc | set | mode | accuracy | partial | g2p sim | vs MLP | learned | p50 ms | tok/s | peak RSS | RSS over torch | note |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-08T19:09:27Z | v1 | symbolic | 0.875 |  |  | +0.875 | 0 | 0.005 | 51212.7 | 48103424 |  |  |
| 2026-12-08T19:09:27Z | v1 | symbolic+time_neurons | 0.875 |  |  | +0.875 | 12 | 0.162 | 13003.5 | 265359360 |  |  |
| 2026-12-08T19:09:27Z | v1 | symbolic+continuum | 0.875 |  |  | +0.875 | 17 | 0.135 | 12845.1 | 265404416 |  |  |
| 2026-12-08T19:09:27Z | v1 | symbolic+hyperfields | 0.875 |  |  | +0.875 | 64 | 0.173 | 12495.9 | 265166848 |  |  |
| 2026-12-08T19:09:27Z | v1 | mlp | 0.000 |  |  | +0.000 | 1941 | 0.060 | 57859.7 | 255635456 |  |  |
| 2026-12-08T19:09:27Z | v1 | tiny_transformer | 0.000 |  |  | +0.000 | 11125 | 0.125 | 11321.6 | 340627456 |  |  |
| 2026-12-08T19:10:26Z | v1 | symbolic | 0.875 |  |  | +0.875 | 0 | 0.005 | 51586.0 | 47722496 |  |  |
| 2026-12-08T19:10:26Z | v1 | symbolic+time_neurons | 0.875 |  |  | +0.875 | 12 | 0.160 | 13040.8 | 265162752 |  |  |
| 2026-12-08T19:10:26Z | v1 | symbolic+continuum | 0.875 |  |  | +0.875 | 17 | 0.141 | 12389.8 | 265490432 |  |  |
| 2026-12-08T19:10:26Z | v1 | symbolic+hyperfields | 0.875 |  |  | +0.875 | 64 | 0.175 | 13061.8 | 265269248 |  |  |
| 2026-12-08T19:10:26Z | v1 | mlp | 0.000 |  |  | +0.000 | 1941 | 0.067 | 53628.8 | 255700992 |  |  |
| 2026-12-08T19:10:26Z | v1 | tiny_transformer | 0.000 |  |  | +0.000 | 11125 | 0.100 | 14060.1 | 340307968 |  |  |
| 2026-12-08T19:21:01Z | v2 | torch_runtime |  |  |  |  | 0 |  |  | 237027328 | 0 |  |
| 2026-12-08T19:21:01Z | v2 | symbolic | 0.852 | 0.950 | 0.887 | +0.759 | 0 | 0.007 | 6568.9 | 36438016 | 0 |  |
| 2026-12-08T19:21:01Z | v2 | symbolic+time_neurons | 0.778 | 0.911 | 0.799 | +0.685 | 20 | 0.126 | 5354.1 | 256720896 | 19693568 |  |
| 2026-12-08T19:21:01Z | v2 | symbolic+continuum | 0.778 | 0.911 | 0.799 | +0.685 | 25 | 0.154 | 4676.3 | 256765952 | 19738624 |  |
| 2026-12-08T19:21:01Z | v2 | symbolic+hyperfields | 0.778 | 0.911 | 0.799 | +0.685 | 72 | 0.188 | 4960.3 | 257511424 | 20484096 |  |
| 2026-12-08T19:21:01Z | v2 | mlp | 0.093 | 0.300 | 0.472 | +0.000 | 7605 | 0.316 | 4605.4 | 255909888 | 18882560 |  |
| 2026-12-08T19:21:01Z | v2 | tiny_transformer | 0.000 | 0.026 | 0.017 | -0.093 | 45873 | 0.163 | 9857.8 | 395116544 | 158089216 |  |
| 2026-12-08T19:21:01Z | v2 | retrieval | 0.352 | 0.543 | 0.472 | +0.259 | 5853 | 0.311 | 4812.7 | 255832064 | 18804736 |  |
| 2026-12-08T19:27:14Z | v2 | torch_runtime |  |  |  |  | 0 |  |  | 237056000 | 0 |  |
| 2026-12-08T19:27:14Z | v2 | symbolic | 0.852 | 0.950 | 0.887 | +0.759 | 0 | 0.007 | 6549.4 | 39186432 | 0 |  |
| 2026-12-08T19:27:14Z | v2 | symbolic+time_neurons | 0.778 | 0.911 | 0.799 | +0.685 | 20 | 0.119 | 5319.5 | 259166208 | 22110208 |  |
| 2026-12-08T19:27:14Z | v2 | symbolic+continuum | 0.778 | 0.911 | 0.799 | +0.685 | 25 | 0.154 | 4710.9 | 259235840 | 22179840 |  |
| 2026-12-08T19:27:14Z | v2 | symbolic+hyperfields | 0.778 | 0.911 | 0.799 | +0.685 | 72 | 0.169 | 5004.2 | 259280896 | 22224896 |  |
| 2026-12-08T19:27:14Z | v2 | mlp | 0.093 | 0.300 | 0.472 | +0.000 | 7605 | 0.309 | 4681.4 | 258445312 | 21389312 |  |
| 2026-12-08T19:27:14Z | v2 | tiny_transformer | 0.000 | 0.026 | 0.017 | -0.093 | 45873 | 0.161 | 9001.8 | 397451264 | 160395264 |  |
| 2026-12-08T19:27:14Z | v2 | retrieval | 0.352 | 0.543 | 0.472 | +0.259 | 5853 | 0.389 | 4572.6 | 258584576 | 21528576 |  |
| 2026-12-08T19:48:58Z | v2 | torch_runtime |  |  |  |  | 0 |  |  | 237170688 | 0 |  |
| 2026-12-08T19:48:58Z | v2 | symbolic | 0.852 | 0.950 | 0.887 | +0.759 | 0 | 0.006 | 6373.9 | 39153664 | 0 |  |
| 2026-12-08T19:48:58Z | v2 | symbolic+time_neurons | 0.778 | 0.911 | 0.799 | +0.685 | 20 | 0.124 | 5140.7 | 260128768 | 22958080 |  |
| 2026-12-08T19:48:58Z | v2 | symbolic+continuum | 0.778 | 0.911 | 0.799 | +0.685 | 25 | 0.163 | 4645.3 | 259219456 | 22048768 |  |
| 2026-12-08T19:48:58Z | v2 | symbolic+hyperfields | 0.778 | 0.911 | 0.799 | +0.685 | 72 | 0.169 | 4698.0 | 259280896 | 22110208 |  |
| 2026-12-08T19:48:58Z | v2 | symbolic+transformer | 0.852 | 0.950 | 0.887 | +0.759 | 1328 | 0.012 | 4868.2 | 259661824 | 22491136 |  |
| 2026-12-08T19:48:58Z | v2 | mlp | 0.093 | 0.300 | 0.472 | +0.000 | 7605 | 0.315 | 4672.5 | 258568192 | 21397504 |  |
| 2026-12-08T19:48:58Z | v2 | tiny_transformer | 0.000 | 0.026 | 0.017 | -0.093 | 45873 | 0.163 | 9799.7 | 397414400 | 160243712 |  |
| 2026-12-08T19:48:58Z | v2 | retrieval | 0.352 | 0.543 | 0.472 | +0.259 | 5853 | 0.313 | 4839.6 | 258588672 | 21417984 |  |
| 2026-12-08T20:29:44Z | v2 | self_supervised | 0.148 | 0.190 | 0.094 | +0.056 | 0 | 0.001 | 109.7 | 53379072 |  |  |

## Superseded runs

- 2026-12-08T19:21:01Z: v1 spelling-to-sound gold was NRL's own output, so symbolic accuracy 1.000 was circular. The MLP and tiny transformer were one closed-set classifier over whole training strings, with no task split, no phoneme inventory, no partial credit, and no access to the stack on lookup tasks. Held-out answers were therefore often impossible to emit. Those rows stay. Later rows use held-out v2 (CMUdict gold) and the fairer baselines.

## Per platform

| device tag | machine | modes | best symbolic tok/s | MLP tok/s |
| --- | --- | --- | ---: | ---: |
| x86-cpu | x86_64 | 38 | 51585.96426604027 | 57859.684729697525 |

## Self-supervised runs

### 2026-12-08T20:29:44Z

Self-supervised mode on held-out v2. The frozen symbolic rows above are unchanged. Halt `fixed_point`. Accepted adjustments 5412. Learned float parameters 0. Fitted table 141516 bytes. Witness next-symbol accuracy 0.32475598935226263. Train next-symbol accuracy 0.3971334819217434. Train-witness residual gap 0.07237749256948078. Stress first failure: {'family': 'homograph', 'id': 'homograph-1-lead', 'level': 1}. CPU Intel(R) Xeon(R) Processor.

## 2026-12-08T20:43:43Z cybernetic core and math layer

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. No GPU was used. ARM CI (`ubuntu-24.04-arm`, device tag `arm-cpu`) has not produced a row in this log. Those numbers were not run. This machine is not a Raspberry Pi.

The cybernetic core is the comparison mode reported beside symbolic. It has 0 learned float parameters. Fitted table 52694 bytes, 3 accepted adjustments, halt `budget_exhausted`. Training residual 476 -> 454. The MLP baseline stays runnable (`pslm/baselines/mlp.py`); its earlier rows stay in the log as frozen history.

Symbolic exact 0.852 partial 0.950. Cybernetic minus symbolic exact -0.019 partial -0.005. Cybernetic does not beat 0.852 exact / 0.950 partial. This run measured exact 0.833 and partial 0.945.

Held-out v2 exact accuracy by task:

| mode | spelling-to-sound | word-composition | phrasebook | ontology |
| --- | ---: | ---: | ---: | ---: |
| symbolic | 0.667 | 1.000 | 1.000 | 1.000 |
| cybernetic | 0.625 | 1.000 | 1.000 | 1.000 |
| symbolic+time_neurons | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+continuum | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+hyperfields | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+transformer | 0.667 | 1.000 | 1.000 | 1.000 |
| mlp | 0.042 | 0.000 | 0.375 | 0.100 |
| tiny_transformer |  |  |  |  |
| retrieval | 0.042 | 0.000 | 1.000 | 1.000 |

| utc | mode | exact | partial | g2p sim | vs symbolic exact | vs cybernetic | learned | fitted bytes | adjustments | halt | p50 ms | p95 ms | tok/s | peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2026-12-08T20:43:43Z | torch_runtime |  |  |  |  |  | 0 |  |  |  |  |  |  | 17104896 |
| 2026-12-08T20:43:43Z | symbolic | 0.852 | 0.950 | 0.887 | 0.000 | 0.019 | 0 |  |  |  | 0.006 | 1.160 | 6638.9 | 39124992 |
| 2026-12-08T20:43:43Z | cybernetic | 0.833 | 0.945 | 0.876 | -0.019 | 0.000 | 0 | 52694 | 3 | budget_exhausted | 0.006 | 0.326 | 23880.1 | 40263680 |
| 2026-12-08T20:43:43Z | symbolic+time_neurons | 0.778 | 0.911 | 0.799 | -0.074 | -0.056 | 20 |  |  |  | 0.153 | 1.276 | 4866.2 | 48939008 |
| 2026-12-08T20:43:43Z | symbolic+continuum | 0.778 | 0.911 | 0.799 | -0.074 | -0.056 | 25 |  |  |  | 0.179 | 1.392 | 4471.3 | 50286592 |
| 2026-12-08T20:43:43Z | symbolic+hyperfields | 0.778 | 0.911 | 0.799 | -0.074 | -0.056 | 72 |  |  |  | 0.209 | 1.348 | 4478.6 | 50216960 |
| 2026-12-08T20:43:43Z | symbolic+transformer | 0.852 | 0.950 | 0.887 | 0.000 | 0.019 | 1328 |  |  |  | 0.046 | 1.870 | 4513.8 | 48865280 |
| 2026-12-08T20:43:43Z | mlp | 0.093 | 0.300 | 0.472 | -0.759 | -0.741 | 7605 |  |  |  | 0.316 | 2.542 | 4528.6 | 39161856 |
| 2026-12-08T20:43:43Z | tiny_transformer |  |  |  |  |  | 0 |  |  |  |  |  |  | 39149568 |
| 2026-12-08T20:43:43Z | retrieval | 0.352 | 0.543 | 0.472 | -0.500 | -0.481 | 5853 |  |  |  | 0.317 | 2.474 | 4855.4 | 39223296 |
| 2026-12-08T20:43:43Z | math | 1.000 |  |  |  |  | 0 |  |  |  | 0.046 | 427.033 | 16.2 | 28266496 |

Math-layer tier accuracy 1.000 (13/13 labeled sentences). Latency p50 0.046 ms, p95 427.033 ms.
Stress cybernetic passed 21/24. First failure level 3 (silent: `honest` -> `HH W AH N S T`).
Tasks in the held-out table: spelling-to-sound, word-composition, phrasebook, ontology.

## 2026-12-08T23:17:53Z cybernetic core and math layer

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. No GPU was used. ARM CI (`ubuntu-24.04-arm`, device tag `arm-cpu`) has not produced a row in this log. Those numbers were not run. This machine is not a Raspberry Pi.

The cybernetic core is the comparison mode reported beside symbolic. It has 0 learned float parameters. Fitted table 52694 bytes, 3 accepted adjustments, halt `budget_exhausted`. Training residual 476 -> 454. The MLP baseline stays runnable (`pslm/baselines/mlp.py`); its earlier rows stay in the log as frozen history.

Symbolic exact 0.852 partial 0.950. Cybernetic minus symbolic exact -0.019 partial -0.005. Cybernetic does not beat 0.852 exact / 0.950 partial. This run measured exact 0.833 and partial 0.945.

Held-out v2 exact accuracy by task:

| mode | spelling-to-sound | word-composition | phrasebook | ontology |
| --- | ---: | ---: | ---: | ---: |
| symbolic | 0.667 | 1.000 | 1.000 | 1.000 |
| cybernetic | 0.625 | 1.000 | 1.000 | 1.000 |
| symbolic+time_neurons | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+continuum | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+hyperfields | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+transformer | 0.667 | 1.000 | 1.000 | 1.000 |
| mlp | 0.042 | 0.000 | 0.375 | 0.100 |
| tiny_transformer |  |  |  |  |
| retrieval | 0.042 | 0.000 | 1.000 | 1.000 |
| self_supervised | 0.000 | 0.000 | 0.500 | 0.400 |
| cybernetic_reservoir | 0.000 | 1.000 | 0.750 | 1.000 |

| utc | mode | exact | partial | g2p sim | vs symbolic exact | vs cybernetic | learned | fitted bytes | adjustments | halt | p50 ms | p95 ms | tok/s | peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2026-12-08T23:17:53Z | torch_runtime |  |  |  |  |  | 0 |  |  |  |  |  |  | 18132992 |
| 2026-12-08T23:17:53Z | symbolic | 0.852 | 0.950 | 0.887 | 0.000 | 0.019 | 0 |  |  |  | 0.007 | 1.172 | 6441.2 | 39124992 |
| 2026-12-08T23:17:53Z | cybernetic | 0.833 | 0.945 | 0.876 | -0.019 | 0.000 | 0 | 52694 | 3 | budget_exhausted | 0.008 | 0.355 | 22596.2 | 41512960 |
| 2026-12-08T23:17:53Z | symbolic+time_neurons | 0.778 | 0.911 | 0.799 | -0.074 | -0.056 | 20 |  |  |  | 0.175 | 1.416 | 4498.9 | 49242112 |
| 2026-12-08T23:17:53Z | symbolic+continuum | 0.778 | 0.911 | 0.799 | -0.074 | -0.056 | 25 |  |  |  | 0.226 | 1.448 | 4087.6 | 48914432 |
| 2026-12-08T23:17:53Z | symbolic+hyperfields | 0.778 | 0.911 | 0.799 | -0.074 | -0.056 | 72 |  |  |  | 0.218 | 1.420 | 4275.8 | 48939008 |
| 2026-12-08T23:17:53Z | symbolic+transformer | 0.852 | 0.950 | 0.887 | 0.000 | 0.019 | 1328 |  |  |  | 0.056 | 1.887 | 4431.0 | 49156096 |
| 2026-12-08T23:17:53Z | mlp | 0.093 | 0.300 | 0.472 | -0.759 | -0.741 | 7605 |  |  |  | 0.344 | 2.486 | 4479.6 | 39297024 |
| 2026-12-08T23:17:53Z | tiny_transformer |  |  |  |  |  | 0 |  |  |  |  |  |  | 39313408 |
| 2026-12-08T23:17:53Z | retrieval | 0.352 | 0.543 | 0.472 | -0.500 | -0.481 | 5853 |  |  |  | 0.338 | 2.510 | 4677.5 | 39358464 |
| 2026-12-08T23:17:53Z | math | 1.000 |  |  |  |  | 0 |  |  |  | 0.054 | 445.686 | 15.5 | 28192768 |
| 2026-12-08T23:17:53Z | self_supervised | 0.148 | 0.190 | 0.094 | -0.704 | -0.685 | 0 | 141516 |  |  | 0.001 | 0.002 | 103.7 | 53530624 |
| 2026-12-08T23:17:53Z | cybernetic_reservoir | 0.519 | 0.548 | 0.066 | -0.333 | -0.315 | 7961 | 231918 | 7961 | fixed_point | 0.075 | 1.436 | 3581.3 | 82120704 |

Math-layer tier accuracy 1.000 (13/13 labeled sentences). Latency p50 0.054 ms, p95 445.686 ms.
Stress cybernetic passed 21/24. First failure level 3 (silent: `honest` -> `HH W AH N S T`).
Tasks in the held-out table: spelling-to-sound, word-composition, phrasebook, ontology.

## 2026-12-08T23:17:53Z reservoir core

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. The reservoir is an integer echo-state map: fixed random weights, saturation, and a rational spectral-radius scale. Only the readout is trained, by the residual loop in `pslm.selfsup`.

Mode `cybernetic` is the v1 discrete core. Alias `cybernetic_v1` (`CyberneticV1` is `CyberneticCore`, and `--mode cybernetic_v1` runs that scorer). Old rows keep the label `cybernetic`. This section prints that row as `cybernetic_v1`. The new mode is `cybernetic_reservoir`. MLP implementation: NumPy fallback. Tiny transformer: skipped (torch not installed (ModuleNotFoundError)).

The reservoir loses to symbolic on exact accuracy (0.519 vs 0.852). Partial credit is lower (0.548 vs 0.950). The readout committed on 26 of 54 held-out items. Abstention keeps the symbolic answer.

Held-out v2, headline reservoir (size 32, density 1/5, spectral radius 4/5, seed 1). Reservoir sha256 `52e530d98673c795684b0974d4c748194dc0a1fcf3fb39965de9ed475568d890`. Fixed reservoir 3251 bytes, 320 frozen edges. Learned readout parameters 7961 (231918 bytes). Halt `fixed_point`. Train next-symbol accuracy 0.378, witness next-symbol accuracy 0.256, gap 0.122. Witness rotation 2, count 300.

Stress passed 14/24. First failure: level 1 typo `happyness` -> `happy+ness` (ok).

| mode | exact | partial | g2p sim | spelling-to-sound | word-composition | phrasebook | ontology | learned | reservoir units | table bytes | reservoir bytes | halt | witness acc | train acc | gap | stress | p50 ms | p95 ms | tok/s | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| symbolic | 0.852 | 0.950 | 0.887 | 0.667 | 1.000 | 1.000 | 1.000 | 0 |  |  |  |  |  |  |  |  | 0.007 | 1.172 | 6441.2 | 39124992 |
| cybernetic_v1 | 0.833 | 0.945 | 0.876 | 0.625 | 1.000 | 1.000 | 1.000 | 0 |  | 52694 |  | budget_exhausted |  |  |  |  | 0.008 | 0.355 | 22596.2 | 41512960 |
| cybernetic_reservoir | 0.519 | 0.548 | 0.066 | 0.000 | 1.000 | 0.750 | 1.000 | 7961 | 32 | 231918 | 3251 | fixed_point | 0.256 | 0.378 | 0.122 | 14/24 | 0.075 | 1.436 | 3581.3 | 82120704 |
| self_supervised | 0.148 | 0.190 | 0.094 | 0.000 | 0.000 | 0.500 | 0.400 | 0 |  | 141516 |  | fixed_point | 0.318 | 0.397 | 0.079 | level 1 homograph `homograph-1-lead` | 0.001 | 0.002 | 103.7 | 53530624 |
| mlp | 0.093 | 0.300 | 0.472 | 0.042 | 0.000 | 0.375 | 0.100 | 7605 |  |  |  |  |  |  |  |  | 0.344 | 2.486 | 4479.6 | 39297024 |
| tiny_transformer |  |  |  |  |  |  |  | 0 |  |  |  |  |  |  |  |  |  |  |  | 39313408 |

Self-supervised learned parameters on this run: 0. Cybernetic v1 fitted table 52694 bytes, halt `budget_exhausted`.

Sweep rows were fixed before the run. The headline is sweep 0. A higher sweep score is reported and is not promoted.

| sweep | size | density | radius | seed | exact | partial | g2p sim | learned | units | halt | witness acc | train acc | gap | stress | reservoir sha256 |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| 0 | 32 | 1/5 | 4/5 | 1 | 0.519 | 0.548 | 0.066 | 7961 | 32 | fixed_point | 0.256 | 0.378 | 0.122 | 14/24 | `52e530d98673c795684b0974d4c748194dc0a1fcf3fb39965de9ed475568d890` |
| 1 | 16 | 1/5 | 4/5 | 1 | 0.481 | 0.506 | 0.056 | 3791 | 16 | fixed_point | 0.260 | 0.317 | 0.057 | 12/24 | `b3299b1c29bb6ec68e9305b289d52cc5bae46986676fac76e371450bd2e5916a` |
| 2 | 32 | 1/5 | 4/5 | 2 | 0.519 | 0.568 | 0.112 | 7842 | 32 | fixed_point | 0.264 | 0.380 | 0.116 | 14/24 | `3d853633560a1917b1d1ece432fc18b9ba4a5828a66d6c23c49fd00ed9733eee` |

## 2026-12-08T23:18:37Z reservoir cybernetic core and math layer

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. No GPU was used. ARM CI (`ubuntu-24.04-arm`, device tag `arm-cpu`) has not produced a row in this log. Those numbers were not run. This machine is not a Raspberry Pi.

Mode `cybernetic` is an alias of `cybernetic_reservoir`. The substrate is a fixed random integer reservoir. Only the readout is trained. Readout cells 24392. Reservoir units 48 (fixed weights 672, not learned). Float parameters 0. Readout bytes 764937, accepted adjustments 24392, halt `fixed_point`. Training residual 64608 -> 29348. Rows labelled `cybernetic` at or before 2026-12-08T20:43:43Z are the explicit rule table and were not relabelled. This run scores that table as `cybernetic_v1` (exact 0.833, partial 0.945). The MLP baseline stays runnable (`pslm/baselines/mlp.py`); its earlier rows stay in the log as frozen history.

Symbolic exact 0.852 partial 0.950. Cybernetic minus symbolic exact -0.278 partial -0.343. The reservoir core loses to the symbolic core. Exact 0.574 versus symbolic 0.852 (reference 0.852). Partial 0.606 versus symbolic 0.950 (reference 0.950).

Held-out v2 exact accuracy by task:

| mode | spelling-to-sound | word-composition | phrasebook | ontology |
| --- | ---: | ---: | ---: | ---: |
| symbolic | 0.667 | 1.000 | 1.000 | 1.000 |
| cybernetic_v1 | 0.625 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir | 0.042 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir_n32_s0 | 0.000 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir_n48_s1 | 0.042 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir_n64_s2 | 0.042 | 1.000 | 1.000 | 1.000 |
| cybernetic | 0.042 | 1.000 | 1.000 | 1.000 |
| symbolic+time_neurons | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+continuum | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+hyperfields | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+transformer | 0.667 | 1.000 | 1.000 | 1.000 |
| mlp | 0.042 | 0.000 | 0.375 | 0.100 |
| tiny_transformer |  |  |  |  |
| retrieval | 0.042 | 0.000 | 1.000 | 1.000 |
| self_supervised | 0.000 | 0.000 | 0.500 | 0.400 |

| utc | mode | exact | partial | g2p sim | vs symbolic exact | vs cybernetic | learned | fitted bytes | adjustments | halt | p50 ms | p95 ms | tok/s | peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2026-12-08T23:18:37Z | torch_runtime |  |  |  |  |  | 0 |  |  |  |  |  |  | 17108992 |
| 2026-12-08T23:18:37Z | symbolic | 0.852 | 0.950 | 0.887 | 0.000 | 0.278 | 0 |  |  |  | 0.012 | 1.565 | 4975.7 | 39124992 |
| 2026-12-08T23:18:37Z | cybernetic_v1 | 0.833 | 0.945 | 0.876 | -0.019 | 0.259 | 0 | 52694 | 3 | budget_exhausted | 0.007 | 0.328 | 22594.2 | 41443328 |
| 2026-12-08T23:18:37Z | cybernetic_reservoir | 0.574 | 0.606 | 0.115 | -0.278 | 0.000 | 24392 | 764937 | 24392 | fixed_point | 4.053 | 8.216 | 293.1 | 82681856 |
| 2026-12-08T23:18:37Z | cybernetic_reservoir_n32_s0 | 0.556 | 0.625 | 0.156 | -0.296 | -0.019 | 22323 | 702318 | 22323 | fixed_point | 3.500 | 7.048 | 292.6 | 80973824 |
| 2026-12-08T23:18:37Z | cybernetic_reservoir_n48_s1 | 0.574 | 0.622 | 0.149 | -0.278 | 0.000 | 24932 | 778867 | 24932 | fixed_point | 4.703 | 9.565 | 253.9 | 83357696 |
| 2026-12-08T23:18:37Z | cybernetic_reservoir_n64_s2 | 0.574 | 0.596 | 0.092 | -0.278 | 0.000 | 26503 | 826687 | 26503 | fixed_point | 3.797 | 7.261 | 314.2 | 84959232 |
| 2026-12-08T23:18:37Z | cybernetic | 0.574 | 0.606 | 0.115 | -0.278 | 0.000 | 24392 | 764937 | 24392 | fixed_point | 4.053 | 8.216 | 293.1 | 82681856 |
| 2026-12-08T23:18:37Z | symbolic+time_neurons | 0.778 | 0.911 | 0.799 | -0.074 | 0.204 | 20 |  |  |  | 0.193 | 1.275 | 4758.9 | 49254400 |
| 2026-12-08T23:18:37Z | symbolic+continuum | 0.778 | 0.911 | 0.799 | -0.074 | 0.204 | 25 |  |  |  | 0.181 | 1.329 | 4352.3 | 48922624 |
| 2026-12-08T23:18:37Z | symbolic+hyperfields | 0.778 | 0.911 | 0.799 | -0.074 | 0.204 | 72 |  |  |  | 0.237 | 1.423 | 4137.1 | 48934912 |
| 2026-12-08T23:18:37Z | symbolic+transformer | 0.852 | 0.950 | 0.887 | 0.000 | 0.278 | 1328 |  |  |  | 0.051 | 2.029 | 4273.7 | 49201152 |
| 2026-12-08T23:18:37Z | mlp | 0.093 | 0.300 | 0.472 | -0.759 | -0.481 | 7605 |  |  |  | 0.373 | 2.569 | 4329.2 | 39362560 |
| 2026-12-08T23:18:37Z | tiny_transformer |  |  |  |  |  | 0 |  |  |  |  |  |  | 39399424 |
| 2026-12-08T23:18:37Z | retrieval | 0.352 | 0.543 | 0.472 | -0.500 | -0.222 | 5853 |  |  |  | 0.314 | 2.665 | 4353.5 | 39358464 |
| 2026-12-08T23:18:37Z | math | 1.000 |  |  |  |  | 0 |  |  |  | 0.052 | 449.475 | 15.5 | 28172288 |
| 2026-12-08T23:18:37Z | self_supervised | 0.148 | 0.190 | 0.094 | -0.704 | -0.426 | 0 | 141516 |  |  | 0.001 | 0.001 | 104.5 | 54460416 |

Math-layer tier accuracy 1.000 (13/13 labeled sentences). Latency p50 0.052 ms, p95 449.475 ms.
Stress cybernetic_v1 passed 21/24. First failure level 3 (silent: `honest` -> `HH W AH N S T`). Reservoir stress passed 17/24. First failure level 2 (ough: `ough-2-through`).
Tasks in the held-out table: spelling-to-sound, word-composition, phrasebook, ontology.

## 2026-12-08T23:18:37Z reservoir readout

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. Held-out v2, 54 items. `cybernetic` is an alias of `cybernetic_reservoir`: the same fit, not a second measurement. Historical `cybernetic` rows at or before 2026-12-08T20:43:43Z stay labelled as the explicit rule table. This run's explicit table is `cybernetic_v1` (reference exact 0.833, partial 0.945). Symbolic reference exact 0.852, partial 0.950. Self-supervised reference exact 0.148, partial 0.190.

The reservoir core loses to the symbolic core on exact accuracy (0.574 vs 0.852).

Witness next-symbol accuracy 0.182469. Train next-symbol accuracy 0.545753. Gap (train minus witness) 0.363284. Residual gap (witness miss rate minus train miss rate) 0.363284. Readout cells 24392. Reservoir units 48. Fixed reservoir weights 672. Readout bytes 764937. Reservoir bytes 2200. Halt `fixed_point`. Reservoir sha256 `5c45ffdd7b6b8b2fff7cd1de9e2c18f4135c8aa03635350f588bac022731f9e6`. Readout sha256 `174ef158c845db2bf5c9682514de49b037dcbf085bdd30fd9898331cd4526814`.

Held-out v2 exact accuracy by task:

| mode | spelling-to-sound | word-composition | phrasebook | ontology |
| --- | ---: | ---: | ---: | ---: |
| symbolic | 0.667 | 1.000 | 1.000 | 1.000 |
| cybernetic_v1 | 0.625 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir | 0.042 | 1.000 | 1.000 | 1.000 |
| cybernetic | 0.042 | 1.000 | 1.000 | 1.000 |
| self_supervised | 0.000 | 0.000 | 0.500 | 0.400 |

| mode | exact | partial | g2p sim | learned readout | reservoir units | fixed weights | table bytes | halt | stress | p50 ms | p95 ms | tok/s | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| symbolic | 0.852 | 0.950 | 0.887 | 0 |  |  |  |  |  | 0.012 | 1.565 | 4975.7 | 39124992 |
| cybernetic_v1 | 0.833 | 0.945 | 0.876 | 0 |  |  | 52694 | budget_exhausted |  | 0.007 | 0.328 | 22594.2 | 41443328 |
| cybernetic_reservoir | 0.574 | 0.606 | 0.115 | 24392 | 48 | 672 | 764937 | fixed_point | 17/24 first 2:ough-2-through | 4.053 | 8.216 | 293.1 | 82681856 |
| cybernetic | 0.574 | 0.606 | 0.115 | 24392 | 48 | 672 | 764937 | fixed_point | 17/24 first 2:ough-2-through | 4.053 | 8.216 | 293.1 | 82681856 |
| self_supervised | 0.148 | 0.190 | 0.094 | 0 |  |  | 141516 | fixed_point |  | 0.001 | 0.001 | 104.5 | 54460416 |
| cybernetic_reservoir_n32_s0 | 0.556 | 0.625 | 0.156 | 22323 | 32 | 416 | 702318 | fixed_point | 16/24 first 2:ough-2-though | 3.500 | 7.048 | 292.6 | 80973824 |
| cybernetic_reservoir_n48_s1 | 0.574 | 0.622 | 0.149 | 24932 | 48 | 672 | 778867 | fixed_point | 18/24 first 2:ough-2-though | 4.703 | 9.565 | 253.9 | 83357696 |
| cybernetic_reservoir_n64_s2 | 0.574 | 0.596 | 0.092 | 26503 | 64 | 1024 | 826687 | fixed_point | 16/24 first 2:ough-2-though | 3.797 | 7.261 | 314.2 | 84959232 |

Sweep seeds and sizes were fixed in `pslm/reservoir/spec.py` before this measurement. Every sweep row is listed.
Tasks: spelling-to-sound, word-composition, phrasebook, ontology.

## 2026-12-08T23:49:57Z hybridization matrix

Run command: `python3 -m pslm.hybrid_matrix --append --repeats 2 --device-tag x86-cpu`. Code commit `d701c450c00a86a9b71081da1fe42e423c6f8abf`. UTC `2026-12-08T23:49:57Z`.

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. Torch 2.15.0+cpu is installed. Neural matmul backend `torch` on CPU. The NumPy fallback was not used. The tiny transformer ran (45873 parameters) and scored exact 0.000.
One process scored every matrix mode after a single fit, so `peak RSS` is the process high-water mark and is monotonic. `VmRSS` is the resident set after that mode's timed pass.
Held-out v2 exact match and token partial credit. Stress is the frozen stress file, scored with the correction fixture.
The reservoir core loses to the symbolic core on exact accuracy (0.574 vs 0.852). Partial credit is 0.606 vs 0.950. The meta-router does not beat 0.852 exact. This run measured exact 0.833 and partial 0.945.
Naive field baselines, still runnable: `mlp`, `tiny_transformer`, `cybernetic_v1`. MLP exact 0.093, tiny transformer exact 0.000, cybernetic_v1 exact 0.833.

Router choices on held-out v2: cybernetic_v1 24, symbolic 30

| mode | exact | partial | spelling | composition | phrasebook | ontology | stress | p50 ms | p95 ms | tok/s | learned | table bytes | peak RSS | VmRSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| symbolic | 0.852 | 0.950 | 0.667 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.010 | 1.410 | 5365.6 | 0 | 0 | 441577472 | 439361536 |
| mlp | 0.093 | 0.300 | 0.042 | 0.000 | 0.375 | 0.100 | 4/24 first homograph-1-lead L1 homograph `lead` -> `L EH AA D` | 0.389 | 3.649 | 2567.4 | 7605 | 0 | 441577472 | 439361536 |
| symbolic+mlp:abstain | 0.778 | 0.876 | 0.667 | 1.000 | 0.875 | 0.700 | 18/24 first typo-1-happyness L1 typo `happyness` -> `ness+ness+ness+ness+ness+ness` | 0.078 | 1.313 | 5790.0 | 7605 | 0 | 441577472 | 439361536 |
| symbolic+mlp:confidence | 0.778 | 0.876 | 0.667 | 1.000 | 0.875 | 0.700 | 18/24 first typo-1-happyness L1 typo `happyness` -> `ness+ness+ness+ness+ness+ness` | 0.082 | 3.272 | 3565.1 | 7605 | 0 | 441577472 | 439361536 |
| tiny_transformer | 0.000 | 0.026 | 0.000 | 0.000 | 0.000 | 0.000 | 2/24 first homograph-1-lead L1 homograph `lead` -> `M` | 0.230 | 1.551 | 2367.1 | 45873 | 0 | 441577472 | 439361536 |
| symbolic+tiny_transformer:abstain | 0.704 | 0.802 | 0.667 | 1.000 | 0.500 | 0.600 | 16/24 first typo-1-happyness L1 typo `happyness` -> `re` | 0.221 | 1.295 | 5927.1 | 45873 | 0 | 441577472 | 439361536 |
| symbolic+tiny_transformer:confidence | 0.704 | 0.802 | 0.667 | 1.000 | 0.500 | 0.600 | 16/24 first typo-1-happyness L1 typo `happyness` -> `re` | 0.222 | 2.215 | 4371.5 | 45873 | 0 | 441577472 | 439361536 |
| cybernetic_v1 | 0.833 | 0.945 | 0.625 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.014 | 1.616 | 4594.0 | 0 | 52694 | 441577472 | 439361536 |
| symbolic+cybernetic_v1:defer | 0.852 | 0.950 | 0.667 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.012 | 1.258 | 5835.6 | 0 | 52694 | 441577472 | 439361536 |
| cybernetic_reservoir | 0.574 | 0.606 | 0.042 | 1.000 | 1.000 | 1.000 | 17/24 first ough-2-through L2 ough `through` -> `P` | 4.207 | 13.904 | 240.4 | 24392 | 767137 | 441577472 | 439361536 |
| symbolic+cybernetic_reservoir:replace | 0.574 | 0.606 | 0.042 | 1.000 | 1.000 | 1.000 | 17/24 first ough-2-through L2 ough `through` -> `P` | 4.063 | 9.270 | 277.1 | 24392 | 767137 | 441577472 | 439373824 |
| symbolic+cybernetic_reservoir:defer | 0.852 | 0.950 | 0.667 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.012 | 1.259 | 6011.0 | 24392 | 767137 | 441577472 | 439373824 |
| self_supervised | 0.148 | 0.190 | 0.000 | 0.000 | 0.500 | 0.400 | 6/24 first homograph-1-lead L1 homograph `lead` -> `S T` | 0.010 | 1.260 | 3503.6 | 0 | 141516 | 441577472 | 439373824 |
| symbolic+time_neurons | 0.778 | 0.911 | 0.500 | 1.000 | 1.000 | 1.000 | 20/24 first ough-2-tough L2 ough `tough` -> `T AW` | 0.142 | 1.402 | 4810.9 | 20 | 0 | 441577472 | 439373824 |
| symbolic+continuum | 0.778 | 0.911 | 0.500 | 1.000 | 1.000 | 1.000 | 20/24 first ough-2-tough L2 ough `tough` -> `T AW` | 0.173 | 1.356 | 4323.9 | 25 | 0 | 441577472 | 439373824 |
| symbolic+hyperfields | 0.778 | 0.911 | 0.500 | 1.000 | 1.000 | 1.000 | 20/24 first ough-2-tough L2 ough `tough` -> `T AW` | 0.201 | 1.349 | 4551.2 | 72 | 0 | 441577472 | 439373824 |
| symbolic+transformer | 0.852 | 0.950 | 0.667 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.014 | 1.897 | 4609.6 | 1328 | 0 | 441577472 | 439373824 |
| retrieval | 0.352 | 0.543 | 0.042 | 0.000 | 1.000 | 1.000 | 6/24 first homograph-1-lead L1 homograph `lead` -> `L EH AA D` | 0.340 | 3.216 | 2984.3 | 5853 | 0 | 441577472 | 439373824 |
| meta_router | 0.833 | 0.945 | 0.625 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.019 | 3.326 | 2468.7 | 85174 | 962352 | 441577472 | 439373824 |

## 2026-12-08T23:59:42Z reservoir cybernetic core and math layer

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. No GPU was used. ARM CI (`ubuntu-24.04-arm`, device tag `arm-cpu`) has not produced a row in this log. Those numbers were not run. This machine is not a Raspberry Pi.

Mode `cybernetic` is an alias of `cybernetic_reservoir`. The substrate is a fixed random integer reservoir. Only the readout is trained. Readout cells 24392. Reservoir units 48 (fixed weights 672, not learned). Float parameters 0. Readout bytes 764937, accepted adjustments 24392, halt `fixed_point`. Training residual 64608 -> 29348. Rows labelled `cybernetic` at or before 2026-12-08T20:43:43Z are the explicit rule table and were not relabelled. This run scores that table as `cybernetic_v1` (exact 0.833, partial 0.945). The MLP baseline stays runnable (`pslm/baselines/mlp.py`); its earlier rows stay in the log as frozen history.

Symbolic exact 0.852 partial 0.950. Cybernetic minus symbolic exact -0.278 partial -0.343. The reservoir core loses to the symbolic core. Exact 0.574 versus symbolic 0.852 (reference 0.852). Partial 0.606 versus symbolic 0.950 (reference 0.950).

Held-out v2 exact accuracy by task:

| mode | spelling-to-sound | word-composition | phrasebook | ontology |
| --- | ---: | ---: | ---: | ---: |
| symbolic | 0.667 | 1.000 | 1.000 | 1.000 |
| cybernetic_v1 | 0.625 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir | 0.042 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir_n32_s0 | 0.000 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir_n48_s1 | 0.042 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir_n64_s2 | 0.042 | 1.000 | 1.000 | 1.000 |
| cybernetic | 0.042 | 1.000 | 1.000 | 1.000 |
| symbolic+time_neurons | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+continuum | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+hyperfields | 0.500 | 1.000 | 1.000 | 1.000 |
| symbolic+transformer | 0.667 | 1.000 | 1.000 | 1.000 |
| mlp | 0.042 | 0.000 | 0.375 | 0.100 |
| tiny_transformer | 0.000 | 0.000 | 0.000 | 0.000 |
| retrieval | 0.042 | 0.000 | 1.000 | 1.000 |
| self_supervised | 0.000 | 0.000 | 0.500 | 0.400 |

| utc | mode | exact | partial | g2p sim | vs symbolic exact | vs cybernetic | learned | fitted bytes | adjustments | halt | p50 ms | p95 ms | tok/s | peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2026-12-08T23:59:42Z | torch_runtime |  |  |  |  |  | 0 |  |  |  |  |  |  | 237240320 |
| 2026-12-08T23:59:42Z | symbolic | 0.852 | 0.950 | 0.887 | 0.000 | 0.278 | 0 |  |  |  | 0.007 | 1.266 | 6088.4 | 39084032 |
| 2026-12-08T23:59:42Z | cybernetic_v1 | 0.833 | 0.945 | 0.876 | -0.019 | 0.259 | 0 | 52694 | 3 | budget_exhausted | 0.006 | 0.327 | 24328.3 | 41521152 |
| 2026-12-08T23:59:42Z | cybernetic_reservoir | 0.574 | 0.606 | 0.115 | -0.278 | 0.000 | 24392 | 764937 | 24392 | fixed_point | 3.572 | 6.849 | 340.5 | 84549632 |
| 2026-12-08T23:59:42Z | cybernetic_reservoir_n32_s0 | 0.556 | 0.625 | 0.156 | -0.296 | -0.019 | 22323 | 702318 | 22323 | fixed_point | 3.244 | 6.444 | 318.8 | 82403328 |
| 2026-12-08T23:59:42Z | cybernetic_reservoir_n48_s1 | 0.574 | 0.622 | 0.149 | -0.278 | 0.000 | 24932 | 778867 | 24932 | fixed_point | 3.561 | 6.923 | 332.7 | 84619264 |
| 2026-12-08T23:59:42Z | cybernetic_reservoir_n64_s2 | 0.574 | 0.596 | 0.092 | -0.278 | 0.000 | 26503 | 826687 | 26503 | fixed_point | 4.000 | 7.696 | 300.2 | 86499328 |
| 2026-12-08T23:59:42Z | cybernetic | 0.574 | 0.606 | 0.115 | -0.278 | 0.000 | 24392 | 764937 | 24392 | fixed_point | 3.572 | 6.849 | 340.5 | 84549632 |
| 2026-12-08T23:59:42Z | symbolic+time_neurons | 0.778 | 0.911 | 0.799 | -0.074 | 0.204 | 20 |  |  |  | 0.139 | 1.357 | 4809.0 | 259170304 |
| 2026-12-08T23:59:42Z | symbolic+continuum | 0.778 | 0.911 | 0.799 | -0.074 | 0.204 | 25 |  |  |  | 0.203 | 1.659 | 3658.2 | 259371008 |
| 2026-12-08T23:59:42Z | symbolic+hyperfields | 0.778 | 0.911 | 0.799 | -0.074 | 0.204 | 72 |  |  |  | 0.214 | 1.384 | 4355.8 | 259223552 |
| 2026-12-08T23:59:42Z | symbolic+transformer | 0.852 | 0.950 | 0.887 | 0.000 | 0.278 | 1328 |  |  |  | 0.017 | 2.211 | 4116.4 | 259735552 |
| 2026-12-08T23:59:42Z | mlp | 0.093 | 0.300 | 0.472 | -0.759 | -0.481 | 7605 |  |  |  | 0.357 | 2.724 | 4235.9 | 258666496 |
| 2026-12-08T23:59:42Z | tiny_transformer | 0.000 | 0.026 | 0.017 | -0.852 | -0.574 | 45873 |  |  |  | 0.166 | 0.210 | 9224.4 | 397451264 |
| 2026-12-08T23:59:42Z | retrieval | 0.352 | 0.543 | 0.472 | -0.500 | -0.222 | 5853 |  |  |  | 0.347 | 2.577 | 3341.1 | 258707456 |
| 2026-12-08T23:59:42Z | math | 1.000 |  |  |  |  | 0 |  |  |  | 0.054 | 468.496 | 14.7 | 28180480 |
| 2026-12-08T23:59:42Z | self_supervised | 0.148 | 0.190 | 0.094 | -0.704 | -0.426 | 0 | 141516 |  |  | 0.001 | 0.002 | 93.9 | 55574528 |

Math-layer tier accuracy 1.000 (13/13 labeled sentences). Latency p50 0.054 ms, p95 468.496 ms.
Stress cybernetic_v1 passed 21/24. First failure level 3 (silent: `honest` -> `HH W AH N S T`). Reservoir stress passed 17/24. First failure level 2 (ough: `ough-2-through`).
Tasks in the held-out table: spelling-to-sound, word-composition, phrasebook, ontology.

## 2026-12-08T23:59:42Z reservoir readout

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. Held-out v2, 54 items. `cybernetic` is an alias of `cybernetic_reservoir`: the same fit, not a second measurement. Historical `cybernetic` rows at or before 2026-12-08T20:43:43Z stay labelled as the explicit rule table. This run's explicit table is `cybernetic_v1` (reference exact 0.833, partial 0.945). Symbolic reference exact 0.852, partial 0.950. Self-supervised reference exact 0.148, partial 0.190.

The reservoir core loses to the symbolic core on exact accuracy (0.574 vs 0.852).

Witness next-symbol accuracy . Train next-symbol accuracy 0.545753. Gap (train minus witness) . Residual gap (witness miss rate minus train miss rate) . Readout cells 24392. Reservoir units 48. Fixed reservoir weights 672. Readout bytes 764937. Reservoir bytes 2200. Halt `fixed_point`. Reservoir sha256 `5c45ffdd7b6b8b2fff7cd1de9e2c18f4135c8aa03635350f588bac022731f9e6`. Readout sha256 `174ef158c845db2bf5c9682514de49b037dcbf085bdd30fd9898331cd4526814`.

Held-out v2 exact accuracy by task:

| mode | spelling-to-sound | word-composition | phrasebook | ontology |
| --- | ---: | ---: | ---: | ---: |
| symbolic | 0.667 | 1.000 | 1.000 | 1.000 |
| cybernetic_v1 | 0.625 | 1.000 | 1.000 | 1.000 |
| cybernetic_reservoir | 0.042 | 1.000 | 1.000 | 1.000 |
| cybernetic | 0.042 | 1.000 | 1.000 | 1.000 |
| self_supervised | 0.000 | 0.000 | 0.500 | 0.400 |

| mode | exact | partial | g2p sim | learned readout | reservoir units | fixed weights | table bytes | halt | stress | p50 ms | p95 ms | tok/s | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| symbolic | 0.852 | 0.950 | 0.887 | 0 |  |  |  |  |  | 0.007 | 1.266 | 6088.4 | 39084032 |
| cybernetic_v1 | 0.833 | 0.945 | 0.876 | 0 |  |  | 52694 | budget_exhausted |  | 0.006 | 0.327 | 24328.3 | 41521152 |
| cybernetic_reservoir | 0.574 | 0.606 | 0.115 | 24392 | 48 | 672 | 764937 | fixed_point | 17/24 first 2:ough-2-through | 3.572 | 6.849 | 340.5 | 84549632 |
| cybernetic | 0.574 | 0.606 | 0.115 | 24392 | 48 | 672 | 764937 | fixed_point | 17/24 first 2:ough-2-through | 3.572 | 6.849 | 340.5 | 84549632 |
| self_supervised | 0.148 | 0.190 | 0.094 | 0 |  |  | 141516 | fixed_point |  | 0.001 | 0.002 | 93.9 | 55574528 |
| cybernetic_reservoir_n32_s0 | 0.556 | 0.625 | 0.156 | 22323 | 32 | 416 | 702318 | fixed_point | 16/24 first 2:ough-2-though | 3.244 | 6.444 | 318.8 | 82403328 |
| cybernetic_reservoir_n48_s1 | 0.574 | 0.622 | 0.149 | 24932 | 48 | 672 | 778867 | fixed_point | 18/24 first 2:ough-2-though | 3.561 | 6.923 | 332.7 | 84619264 |
| cybernetic_reservoir_n64_s2 | 0.574 | 0.596 | 0.092 | 26503 | 64 | 1024 | 826687 | fixed_point | 16/24 first 2:ough-2-though | 4.000 | 7.696 | 300.2 | 86499328 |

Sweep seeds and sizes were fixed in `pslm/reservoir/spec.py` before this measurement. Every sweep row is listed.
Tasks: spelling-to-sound, word-composition, phrasebook, ontology.

## 2026-12-09T00:04:29Z hybridization matrix

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. Torch 2.15.0+cpu is installed. Neural matmul backend `torch` on CPU. The NumPy fallback was not used.
One process scored every matrix mode after a single fit, so `peak RSS` is the process high-water mark and is monotonic. `VmRSS` is the resident set after that mode's timed pass.
Held-out v2 exact match and token partial credit. Stress is the frozen stress file, scored with the correction fixture.
The reservoir core loses to the symbolic core on exact accuracy (0.574 vs 0.852). Partial credit is 0.606 vs 0.950. The meta-router does not beat 0.852 exact. This run measured exact 0.833 and partial 0.945.
Naive field baselines, still runnable: `mlp`, `tiny_transformer`, `cybernetic_v1`. MLP exact 0.093, tiny transformer exact 0.000, cybernetic_v1 exact 0.833.

Router choices on held-out v2: cybernetic_v1 24, symbolic 30

| mode | exact | partial | spelling | composition | phrasebook | ontology | stress | p50 ms | p95 ms | tok/s | learned | table bytes | peak RSS | VmRSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| symbolic | 0.852 | 0.950 | 0.667 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.009 | 1.403 | 5358.6 | 0 | 0 | 441384960 | 438886400 |
| mlp | 0.093 | 0.300 | 0.042 | 0.000 | 0.375 | 0.100 | 4/24 first homograph-1-lead L1 homograph `lead` -> `L EH AA D` | 0.389 | 3.847 | 2454.6 | 7605 | 0 | 441384960 | 438886400 |
| symbolic+mlp:abstain | 0.778 | 0.876 | 0.667 | 1.000 | 0.875 | 0.700 | 18/24 first typo-1-happyness L1 typo `happyness` -> `ness+ness+ness+ness+ness+ness` | 0.081 | 1.370 | 5610.5 | 7605 | 0 | 441384960 | 438886400 |
| symbolic+mlp:confidence | 0.778 | 0.876 | 0.667 | 1.000 | 0.875 | 0.700 | 18/24 first typo-1-happyness L1 typo `happyness` -> `ness+ness+ness+ness+ness+ness` | 0.083 | 3.271 | 3516.6 | 7605 | 0 | 441384960 | 438886400 |
| tiny_transformer | 0.000 | 0.026 | 0.000 | 0.000 | 0.000 | 0.000 | 2/24 first homograph-1-lead L1 homograph `lead` -> `M` | 0.245 | 1.655 | 2271.9 | 45873 | 0 | 441384960 | 438886400 |
| symbolic+tiny_transformer:abstain | 0.704 | 0.802 | 0.667 | 1.000 | 0.500 | 0.600 | 16/24 first typo-1-happyness L1 typo `happyness` -> `re` | 0.209 | 1.344 | 5756.0 | 45873 | 0 | 441384960 | 438886400 |
| symbolic+tiny_transformer:confidence | 0.704 | 0.802 | 0.667 | 1.000 | 0.500 | 0.600 | 16/24 first typo-1-happyness L1 typo `happyness` -> `re` | 0.213 | 2.327 | 4204.6 | 45873 | 0 | 441384960 | 438886400 |
| cybernetic_v1 | 0.833 | 0.945 | 0.625 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.016 | 1.683 | 4389.5 | 0 | 52694 | 441384960 | 438886400 |
| symbolic+cybernetic_v1:defer | 0.852 | 0.950 | 0.667 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.013 | 1.361 | 5638.9 | 0 | 52694 | 441384960 | 438886400 |
| cybernetic_reservoir | 0.574 | 0.606 | 0.042 | 1.000 | 1.000 | 1.000 | 17/24 first ough-2-through L2 ough `through` -> `P` | 4.233 | 10.328 | 258.7 | 24392 | 767137 | 441384960 | 438886400 |
| symbolic+cybernetic_reservoir:replace | 0.574 | 0.606 | 0.042 | 1.000 | 1.000 | 1.000 | 17/24 first ough-2-through L2 ough `through` -> `P` | 4.225 | 9.570 | 262.6 | 24392 | 767137 | 441384960 | 438886400 |
| symbolic+cybernetic_reservoir:defer | 0.852 | 0.950 | 0.667 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.020 | 1.950 | 4410.2 | 24392 | 767137 | 441384960 | 438886400 |
| self_supervised | 0.148 | 0.190 | 0.000 | 0.000 | 0.500 | 0.400 | 6/24 first homograph-1-lead L1 homograph `lead` -> `S T` | 0.021 | 1.678 | 2681.7 | 0 | 141516 | 441384960 | 438886400 |
| symbolic+time_neurons | 0.778 | 0.911 | 0.500 | 1.000 | 1.000 | 1.000 | 20/24 first ough-2-tough L2 ough `tough` -> `T AW` | 0.168 | 1.816 | 3510.2 | 20 | 0 | 441384960 | 438886400 |
| symbolic+continuum | 0.778 | 0.911 | 0.500 | 1.000 | 1.000 | 1.000 | 20/24 first ough-2-tough L2 ough `tough` -> `T AW` | 0.250 | 2.824 | 2831.5 | 25 | 0 | 441384960 | 438886400 |
| symbolic+hyperfields | 0.778 | 0.911 | 0.500 | 1.000 | 1.000 | 1.000 | 20/24 first ough-2-tough L2 ough `tough` -> `T AW` | 0.222 | 2.526 | 2990.3 | 72 | 0 | 441384960 | 438886400 |
| symbolic+transformer | 0.852 | 0.950 | 0.667 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.021 | 2.425 | 3563.5 | 1328 | 0 | 441384960 | 438886400 |
| retrieval | 0.352 | 0.543 | 0.042 | 0.000 | 1.000 | 1.000 | 6/24 first homograph-1-lead L1 homograph `lead` -> `L EH AA D` | 0.451 | 4.207 | 2207.7 | 5853 | 0 | 441384960 | 438886400 |
| meta_router | 0.833 | 0.945 | 0.625 | 1.000 | 1.000 | 1.000 | 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T` | 0.026 | 4.076 | 1943.8 | 85174 | 962352 | 441384960 | 438886400 |

## 2026-12-09T00:22:39Z field generator

CPU `Intel(R) Xeon(R) Processor` on `x86_64` (x86-cpu). CPU only. No GPU was used.

Modes `field_reservoir`, `field_continuum`, and `field_gated` on held-out v2. Symbolic exact 0.852 partial 0.950. The reference symbolic score on this set is 0.852 exact / 0.950 partial. Numbers below are this run. A lower score is the measurement, not a rounded success.

`field_reservoir` is the discrete readout field. Its strings were checked against `ReadoutModel.answer` in the same process. `field_continuum` and `field_gated` call the discontinuous argmax on heat-kernel score enclosures only when the symbolic status is ok and at least two candidates exist. One candidate keeps the symbolic string. A certified margin at or below 2^{-8} abstains. `field_gated` abstains when the decision is not the symbolic output. Peak count, a real extension of the hypervector hash, and a real extension of a reservoir code bit are refused. They are not given a modulus and they are not scored.

| mode | exact | partial | g2p sim | vs symbolic | learned | modulus checks | multi-candidate | abstained | switched | tok/s | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| symbolic | 0.852 | 0.950 | 0.887 |  | 0 |  |  |  |  | 5870.4 | 39194624 |
| field_reservoir | 0.574 | 0.606 | 0.115 | -0.278 | 24392 | 100/100 | 0 | 0 | 0 | 244.2 | 80302080 |
| field_continuum | 0.574 | 0.586 | 0.069 | -0.278 | 0 | 84/84 | 22 | 22 | 0 | 284.6 | 53170176 |
| field_gated | 0.574 | 0.586 | 0.069 | -0.278 | 0 | 84/84 | 22 | 22 | 0 | 290.8 | 53583872 |

`field_reservoir` exact 0.574 partial 0.606 tok/s 244.2 peak RSS 80302080. It differs from this run's symbolic exact. This measurement is not above 0.852 exact and 0.950 partial. Modulus checks 100/100.
`field_continuum` exact 0.574 partial 0.586 tok/s 284.6 peak RSS 53170176. It differs from this run's symbolic exact. This measurement is not above 0.852 exact and 0.950 partial. Modulus checks 84/84.
`field_gated` exact 0.574 partial 0.586 tok/s 290.8 peak RSS 53583872. It differs from this run's symbolic exact. This measurement is not above 0.852 exact and 0.950 partial. Modulus checks 84/84.
`field_reservoir` matched the existing readout string on every held-out item in this process.
Refused as non-continuous: time_neurons.peak_count, hyperfields.real_extension, reservoir.code_bit.
