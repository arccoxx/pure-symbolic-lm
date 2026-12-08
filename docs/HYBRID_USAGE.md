# Hybrid usage

Every mode stays available. This page recommends a default from one held-out v2 run. It does not turn modes off.

Run command: `python3 -m pslm.hybrid_matrix --append --repeats 2 --device-tag x86-cpu`. Commit `d701c450c00a86a9b71081da1fe42e423c6f8abf`. UTC `2026-12-08T23:49:57Z`. CPU only, Intel Xeon, device tag `x86-cpu`. Torch `2.15.0+cpu` was installed and used; the NumPy fallback was not. The tiny transformer trained (45873 parameters) and scored exact 0.000. That zero is a measurement, not a skipped install. The same rows are in `benchmarks/results.jsonl`. Unit tests before this run: `python3 -m unittest discover -s tests -v` (168 passed, 1 skipped). The skip is `test_measure_sizes.MeasureSizeTests.test_jsonl_accumulator_byte_count` because `zstd` and `xz` are not installed. That skip is a pre-existing size-log test, not a matrix mode.

## What the field ships

The naive explicitly structured discrete baselines are still the reference implementation:

- `mlp`: exact 0.093, partial 0.300. Historical MLP sequence decoder. It does not see the stack or the homograph table, so an ambiguous spelling can receive a guess. This is a field baseline, not a symbolic combination.
- `tiny_transformer`: exact 0.000, partial 0.026. Historical one-layer torch transformer over characters. It does not see the stack. If torch is not installed the mode returns unknown and the trace says so. This is a field baseline.
- `cybernetic_v1`: exact 0.833, partial 0.945. Historical explicit NRL table. Unambiguous spellings are read from the fitted table. Homographs stay unknown and list both readings. Every other task stays on the symbolic core. This is the explicit rule table the field ships.

These three do not become the default just because they are familiar. On this run they are behind the symbolic core on exact match. They remain callable.

## Headline

`cybernetic_reservoir` is the reservoir core. Headline reservoir. The integer substrate stays frozen. On unambiguous spelling-to-sound, a readout string other than unknown replaces the symbolic pronunciation. If the readout abstains, the symbolic answer stands. Homographs and contradictions stay unknown. Other tasks stay symbolic.

Held-out v2 exact 0.574, partial 0.606. Symbolic exact 0.852, partial 0.950. Meta-router exact 0.833, partial 0.945.

## Default

The default on this measurement is `symbolic` (exact 0.852, partial 0.950, learned parameters 0). Ties break toward fewer learned parameters, then fewer table bytes, then the mode name.

## Modes

Shared hits such as `g2p-cat`, `g2p-fish`, and `g2p-ship` are items this mode matches while some other mode misses. They are not unique recoveries. The edge-case line names an item another mode matches and this mode misses.

### `symbolic`

Frozen symbolic core alone. No learned fallback. Ambiguous spellings and contradictions are unknown and the trace lists every reading or edge.

Held-out exact 0.852, partial 0.950. Best task family on exact rate: ontology (1.000). Stress: 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`.

### `mlp`

Historical MLP sequence decoder. It does not see the stack or the homograph table, so an ambiguous spelling can receive a guess. This is a field baseline, not a symbolic combination.

Held-out exact 0.093, partial 0.300. Best task family on exact rate: phrasebook (0.375). Stress: 4/24 first homograph-1-lead L1 homograph `lead` -> `L EH AA D`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `phr-qwerty asdf` (phrasebook), `phr-blorp fnord` (phrasebook).
Edge cases where another mode wins: `g2p-fish` (spelling-to-sound) goes to `symbolic`; `g2p-ship` (spelling-to-sound) goes to `symbolic`; `g2p-light` (spelling-to-sound) goes to `symbolic`.

### `symbolic+mlp:abstain`

Symbolic first. The MLP runs only when the symbolic status is unknown and the input is not an ambiguous spelling or a contradiction. A confident symbolic answer is kept.

Held-out exact 0.778, partial 0.876. Best task family on exact rate: word-composition (1.000). Stress: 18/24 first typo-1-happyness L1 typo `happyness` -> `ness+ness+ness+ness+ness+ness`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`; `phr-xyzzy plugh` (phrasebook) goes to `symbolic`; `onto-zzzz IsA` (ontology) goes to `symbolic`.

### `symbolic+mlp:confidence`

Symbolic first. Status ok with no same-span spelling tie is kept. On a same-span tie the MLP may select only one of those tied candidates. On a non-ambiguous unknown the MLP may emit a new string. Ambiguous input and contradictions stay unknown.

Held-out exact 0.778, partial 0.876. Best task family on exact rate: word-composition (1.000). Stress: 18/24 first typo-1-happyness L1 typo `happyness` -> `ness+ness+ness+ness+ness+ness`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`; `phr-xyzzy plugh` (phrasebook) goes to `symbolic`; `onto-zzzz IsA` (ontology) goes to `symbolic`.

### `tiny_transformer`

Historical one-layer torch transformer over characters. It does not see the stack. If torch is not installed the mode returns unknown and the trace says so. This is a field baseline.

Held-out exact 0.000, partial 0.026. Best task family on exact rate: ontology (0.000). Stress: 2/24 first homograph-1-lead L1 homograph `lead` -> `M`.
No held-out item is uniquely recovered by this mode in the recorded outputs.
Edge cases where another mode wins: `g2p-cat` (spelling-to-sound) goes to `symbolic`; `g2p-fish` (spelling-to-sound) goes to `symbolic`; `g2p-ship` (spelling-to-sound) goes to `symbolic`.

### `symbolic+tiny_transformer:abstain`

Symbolic first. The tiny transformer runs only when the symbolic status is unknown and the input is not ambiguous or a contradiction.

Held-out exact 0.704, partial 0.802. Best task family on exact rate: word-composition (1.000). Stress: 16/24 first typo-1-happyness L1 typo `happyness` -> `re`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`; `phr-xyzzy plugh` (phrasebook) goes to `symbolic`; `phr-qwerty asdf` (phrasebook) goes to `symbolic`.

### `symbolic+tiny_transformer:confidence`

Symbolic first. A same-span tie may be broken only by a tiny-transformer string that is already one of the tied candidates. Non-ambiguous unknowns may take a new string. Ambiguous input stays unknown.

Held-out exact 0.704, partial 0.802. Best task family on exact rate: word-composition (1.000). Stress: 16/24 first typo-1-happyness L1 typo `happyness` -> `re`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`; `phr-xyzzy plugh` (phrasebook) goes to `symbolic`; `phr-qwerty asdf` (phrasebook) goes to `symbolic`.

### `cybernetic_v1`

Historical explicit NRL table. Unambiguous spellings are read from the fitted table. Homographs stay unknown and list both readings. Every other task stays on the symbolic core. This is the explicit rule table the field ships.

Held-out exact 0.833, partial 0.945. Best task family on exact rate: ontology (1.000). Stress: 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-small` (spelling-to-sound) goes to `symbolic`; `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`.

### `symbolic+cybernetic_v1:defer`

Symbolic first. The v1 table is consulted only when spelling-to-sound is unknown and the spelling is not ambiguous. A symbolic hit is kept.

Held-out exact 0.852, partial 0.950. Best task family on exact rate: ontology (1.000). Stress: 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`.

### `cybernetic_reservoir`

Headline reservoir. The integer substrate stays frozen. On unambiguous spelling-to-sound, a readout string other than unknown replaces the symbolic pronunciation. If the readout abstains, the symbolic answer stands. Homographs and contradictions stay unknown. Other tasks stay symbolic.

Held-out exact 0.574, partial 0.606. Best task family on exact rate: ontology (1.000). Stress: 17/24 first ough-2-through L2 ough `through` -> `P`.
Items this mode gets right while another mode misses: `g2p-music` (spelling-to-sound), `morph-unbig` (word-composition), `morph-biging` (word-composition).
Edge cases where another mode wins: `g2p-cat` (spelling-to-sound) goes to `symbolic`; `g2p-fish` (spelling-to-sound) goes to `symbolic`; `g2p-ship` (spelling-to-sound) goes to `symbolic`.

### `symbolic+cybernetic_reservoir:replace`

Same combination as cybernetic_reservoir. The readout replaces an unambiguous symbolic pronunciation when it emits a string. The name exists so the replace policy is not implicit.

Held-out exact 0.574, partial 0.606. Best task family on exact rate: ontology (1.000). Stress: 17/24 first ough-2-through L2 ough `through` -> `P`.
Items this mode gets right while another mode misses: `g2p-music` (spelling-to-sound), `morph-unbig` (word-composition), `morph-biging` (word-composition).
Edge cases where another mode wins: `g2p-cat` (spelling-to-sound) goes to `symbolic`; `g2p-fish` (spelling-to-sound) goes to `symbolic`; `g2p-ship` (spelling-to-sound) goes to `symbolic`.

### `symbolic+cybernetic_reservoir:defer`

Symbolic first. The readout is used only when spelling-to-sound is unknown and the spelling is not ambiguous. A symbolic hit is not replaced.

Held-out exact 0.852, partial 0.950. Best task family on exact rate: ontology (1.000). Stress: 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`.

### `self_supervised`

Discrete next-symbol table from the self-supervised fitter. It does not consult the homograph list. Learned float parameters stay 0.

Held-out exact 0.148, partial 0.190. Best task family on exact rate: phrasebook (0.500). Stress: 6/24 first homograph-1-lead L1 homograph `lead` -> `S T`.
Items this mode gets right while another mode misses: `phr-xyzzy plugh` (phrasebook), `phr-qwerty asdf` (phrasebook), `phr-blorp fnord` (phrasebook).
Edge cases where another mode wins: `g2p-cat` (spelling-to-sound) goes to `symbolic`; `g2p-fish` (spelling-to-sound) goes to `symbolic`; `g2p-ship` (spelling-to-sound) goes to `symbolic`.

### `symbolic+time_neurons`

Symbolic candidates re-ranked by the time-neuron substrate. The ranker cannot emit a string the core did not offer. Unknown and contradiction stay unknown.

Held-out exact 0.778, partial 0.911. Best task family on exact rate: ontology (1.000). Stress: 20/24 first ough-2-tough L2 ough `tough` -> `T AW`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-green` (spelling-to-sound) goes to `symbolic`; `g2p-tree` (spelling-to-sound) goes to `symbolic`; `g2p-book` (spelling-to-sound) goes to `symbolic`.

### `symbolic+continuum`

Symbolic candidates re-ranked by the continuum substrate. The ranker cannot emit a string the core did not offer. Unknown and contradiction stay unknown.

Held-out exact 0.778, partial 0.911. Best task family on exact rate: ontology (1.000). Stress: 20/24 first ough-2-tough L2 ough `tough` -> `T AW`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-green` (spelling-to-sound) goes to `symbolic`; `g2p-tree` (spelling-to-sound) goes to `symbolic`; `g2p-book` (spelling-to-sound) goes to `symbolic`.

### `symbolic+hyperfields`

Symbolic candidates re-ranked by the hyperfields substrate. The ranker cannot emit a string the core did not offer. Unknown and contradiction stay unknown.

Held-out exact 0.778, partial 0.911. Best task family on exact rate: ontology (1.000). Stress: 20/24 first ough-2-tough L2 ough `tough` -> `T AW`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-green` (spelling-to-sound) goes to `symbolic`; `g2p-tree` (spelling-to-sound) goes to `symbolic`; `g2p-book` (spelling-to-sound) goes to `symbolic`.

### `symbolic+transformer`

The small tie router. It may change a spelling only when two rules consume the same span. Otherwise it repeats the core. Ambiguous spellings stay unknown.

Held-out exact 0.852, partial 0.950. Best task family on exact rate: ontology (1.000). Stress: 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`.

### `retrieval`

Phrasebook and ontology come from the symbolic stack. Spelling and word composition come from a separate MLP, which does not see the homograph table. This is the existing retrieval baseline.

Held-out exact 0.352, partial 0.543. Best task family on exact rate: ontology (1.000). Stress: 6/24 first homograph-1-lead L1 homograph `lead` -> `L EH AA D`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `phr-good morning` (phrasebook), `phr-thank you` (phrasebook).
Edge cases where another mode wins: `g2p-fish` (spelling-to-sound) goes to `symbolic`; `g2p-ship` (spelling-to-sound) goes to `symbolic`; `g2p-light` (spelling-to-sound) goes to `symbolic`.

### `meta_router`

Another scored mode. The key is task, symbolic status, whether the input is ambiguous, and whether a same-span tie exists. The chosen mode is the one with the best exact count on training rows with that key, then partial credit, then fewer learned parameters, then the mode name. Ambiguous input and contradictions are not delegated. Held-out v2 and the stress set are not read while the table is fit.

Held-out exact 0.833, partial 0.945. Best task family on exact rate: ontology (1.000). Stress: 21/24 first silent-3-honest L3 silent `honest` -> `HH W AH N S T`.
Items this mode gets right while another mode misses: `g2p-cat` (spelling-to-sound), `g2p-fish` (spelling-to-sound), `g2p-ship` (spelling-to-sound).
Edge cases where another mode wins: `g2p-small` (spelling-to-sound) goes to `symbolic`; `g2p-stone` (spelling-to-sound) goes to `symbolic+time_neurons`.

Router choice counts on held-out v2: {"cybernetic_v1": 24, "symbolic": 30}.
