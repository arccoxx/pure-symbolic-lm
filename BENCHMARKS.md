# Benchmarks

Append-only. Each run adds lines to `benchmarks/results.jsonl` and this file is regenerated from that log.
CI runs the suite on every push. It does not commit back onto the pull-request branch (that would retrigger itself).
The appended CI line is pushed to the `benchmark-log` branch. Local runs append on the working branch.
A Raspberry Pi is `scripts/bench_platform.sh raspberry-pi`. The device tag is recorded; this sandbox is not a Pi.

Symbolic parameters are rules, roots, phrases, definitions, descriptions, and edges. Learned parameters are MLP weights, transformer weights, or the small neural readout. The core's learned count is 0.
G2P gold is the frozen NRL reference, not CMUdict. Phrasebook and ontology held-out items include lookups the table can answer, explicit unknowns, and flexible prompts the table was never given.
Neural readouts are fixed seeded coefficients. They run on the trace and pass the core string through, so their accuracy matches the core. The MLP and tiny transformer are trained only on the train split.
DistilGPT2 is not downloaded. Each row's `hf_baseline` field records that skip when transformers is absent.

| utc | commit | mode | device tag | backend | accuracy | vs MLP | learned params | stack bytes | p50 ms | p95 ms | tok/s | peak RSS | note |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-08T19:09:27Z | `a55af1b` | symbolic | x86-cpu | pure-python | 0.875 | +0.875 | 0 | 1901993 | 0.005 | 0.145 | 51212.7 | 48103424 |  |
| 2026-12-08T19:09:27Z | `a55af1b` | symbolic+time_neurons | x86-cpu | cpu | 0.875 | +0.875 | 12 | 1901993 | 0.162 | 0.270 | 13003.5 | 265359360 |  |
| 2026-12-08T19:09:27Z | `a55af1b` | symbolic+continuum | x86-cpu | cpu | 0.875 | +0.875 | 17 | 1901993 | 0.135 | 0.288 | 12845.1 | 265404416 |  |
| 2026-12-08T19:09:27Z | `a55af1b` | symbolic+hyperfields | x86-cpu | cpu | 0.875 | +0.875 | 64 | 1901993 | 0.173 | 0.307 | 12495.9 | 265166848 |  |
| 2026-12-08T19:09:27Z | `a55af1b` | mlp | x86-cpu | cpu | 0.000 | +0.000 | 1941 | 1901993 | 0.060 | 0.072 | 57859.7 | 255635456 |  |
| 2026-12-08T19:09:27Z | `a55af1b` | tiny_transformer | x86-cpu | cpu | 0.000 | +0.000 | 11125 | 1901993 | 0.125 | 0.144 | 11321.6 | 340627456 |  |
| 2026-12-08T19:10:26Z | `1074085` | symbolic | x86-cpu | pure-python | 0.875 | +0.875 | 0 | 1901993 | 0.005 | 0.133 | 51586.0 | 47722496 |  |
| 2026-12-08T19:10:26Z | `1074085` | symbolic+time_neurons | x86-cpu | cpu | 0.875 | +0.875 | 12 | 1901993 | 0.160 | 0.277 | 13040.8 | 265162752 |  |
| 2026-12-08T19:10:26Z | `1074085` | symbolic+continuum | x86-cpu | cpu | 0.875 | +0.875 | 17 | 1901993 | 0.141 | 0.317 | 12389.8 | 265490432 |  |
| 2026-12-08T19:10:26Z | `1074085` | symbolic+hyperfields | x86-cpu | cpu | 0.875 | +0.875 | 64 | 1901993 | 0.175 | 0.261 | 13061.8 | 265269248 |  |
| 2026-12-08T19:10:26Z | `1074085` | mlp | x86-cpu | cpu | 0.000 | +0.000 | 1941 | 1901993 | 0.067 | 0.077 | 53628.8 | 255700992 |  |
| 2026-12-08T19:10:26Z | `1074085` | tiny_transformer | x86-cpu | cpu | 0.000 | +0.000 | 11125 | 1901993 | 0.100 | 0.125 | 14060.1 | 340307968 |  |

## Per platform

| device tag | machine | modes | best symbolic tok/s | MLP tok/s |
| --- | --- | --- | ---: | ---: |
| x86-cpu | x86_64 | 12 | 51585.96426604027 | 57859.684729697525 |
