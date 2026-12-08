# Benchmarks

Append-only. Each run adds lines to `benchmarks/results.jsonl` and this file is regenerated from that log.
CI runs the suite on every push. It does not commit back onto the pull-request branch (that would retrigger itself).
The appended CI line is pushed to the `benchmark-log` branch. Local runs append on the working branch.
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
