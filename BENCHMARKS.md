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
