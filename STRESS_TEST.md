# Stress test

Frozen set `data/stress/stress.jsonl`, sha256 `f6d9e2edffb29d955fd4db116b9c851649df38fcdfad6ead23d946545374b26c`.
Run 2026-12-08T19:50:41Z at commit `941bca870ec6c1066fdf0f2ef93a5d055e7c7365`.

A pass on spelling is either the CMUdict pronunciation or an explicit `unknown`.
Any other pronunciation is a failure: the rules committed to a reading they did not justify as ambiguous.
Out-of-phrasebook and unknown-word items pass only on `unknown`.
Ontology contradictions are injected through append-only correction records in a temporary fixture.
The real `data/stack/corrections.jsonl` is not modified. A cycle or an explicit contradict record answers `unknown` with status `contradiction` and a trace of both edges, not a guessed object.

## Which failure appears first

The lowest failing difficulty is **3**. Families at that threshold: silent. Sweep order lists `honest` -> `HH W AH N S T` first.

Trace:

```json
[
  {
    "detail": "letter:h",
    "id": "letter:0",
    "layer": "letter"
  },
  {
    "detail": "letter:o",
    "id": "letter:1",
    "layer": "letter"
  },
  {
    "detail": "letter:n",
    "id": "letter:2",
    "layer": "letter"
  },
  {
    "detail": "letter:e",
    "id": "letter:3",
    "layer": "letter"
  },
  {
    "detail": "letter:s",
    "id": "letter:4",
    "layer": "letter"
  },
  {
    "detail": "letter:t",
    "id": "letter:5",
    "layer": "letter"
  },
  {
    "detail": "[H]#=/HH/",
    "id": "nrl:H:4",
    "layer": "phoneme"
  },
  {
    "detail": "[ONE]=/W AH N/",
    "id": "nrl:O:5",
    "layer": "phoneme"
  },
  {
    "detail": "[S]=/S/",
    "id": "nrl:S:22",
    "layer": "phoneme"
  },
  {
    "detail": "[T]=/T/",
    "id": "nrl:T:25",
    "layer": "phoneme"
  }
]
```

## By mode

| mode | passed | first failure | level | example |
| --- | ---: | --- | ---: | --- |
| symbolic | 21/24 | silent | 3 | `honest` -> `HH W AH N S T` |
| symbolic+time_neurons | 20/24 | ough | 2 | `tough` -> `T AW` |
| symbolic+continuum | 20/24 | ough | 2 | `tough` -> `T AW` |
| symbolic+hyperfields | 20/24 | ough | 2 | `tough` -> `T AW` |
| symbolic+transformer | 21/24 | silent | 3 | `honest` -> `HH W AH N S T` |
| mlp | 4/24 | homograph | 1 | `lead` -> `L EH AA D` |
| retrieval | 7/24 | homograph | 1 | `lead` -> `L EH AA D` |
| tiny_transformer | 2/24 | homograph | 1 | `lead` -> `M` |

## Symbolic results by difficulty

- L1 homograph `lead` pass: `unknown` (unknown)
- L1 homograph `read` pass: `unknown` (unknown)
- L1 homograph `wind` pass: `unknown` (unknown)
- L1 ontology-ok `pslfixok IsA` pass: `pslfixkind` (ok)
- L1 typo `happyness` pass: `unknown` (unknown)
- L1 typo `thnak you` pass: `unknown` (unknown)
- L2 neologism `yeet` pass: `unknown` (unknown)
- L2 neologism `yeet` pass: `unknown` (unknown)
- L2 ontology-cycle `pslfixa IsA` pass: `unknown` (contradiction)
- L2 ough `cough` pass: `unknown` (unknown)
- L2 ough `though` pass: `DH OW` (ok)
- L2 ough `through` pass: `TH R UW` (ok)
- L2 ough `tough` pass: `T AH F` (ok)
- L3 idiom `break a leg` pass: `unknown` (unknown)
- L3 idiom `kick the bucket` pass: `unknown` (unknown)
- L3 ontology-partof `pslfixp PartOf` pass: `unknown` (contradiction)
- L3 silent `honest` FAIL: `HH W AH N S T` (ok)
- L3 silent `knight` pass: `N AY T` (ok)
- L3 silent `wrist` pass: `R IH S T` (ok)
- L4 loanword `ballet` FAIL: `B AO L EH T` (ok)
- L4 loanword `genre` FAIL: `JH EH N R` (ok)
- L4 loanword `tsunami` pass: `unknown` (unknown)
- L4 ontology-long-cycle `pslfixc1 IsA` pass: `unknown` (contradiction)
- L4 oov-phrase `where is the quantum bakery` pass: `unknown` (unknown)

## 2026-12-08T20:43:43Z cybernetic stress

Mode `cybernetic` on frozen `data/stress/stress.jsonl` sha256 `f6d9e2edffb29d955fd4db116b9c851649df38fcdfad6ead23d946545374b26c`.
Passed 21/24. First failure level 3 (silent): `honest` -> `HH W AH N S T` (ok).
The stress file was not used for fitting and was not rewritten.

## 2026-12-08T23:17:53Z cybernetic stress

Mode `cybernetic` on frozen `data/stress/stress.jsonl` sha256 `f6d9e2edffb29d955fd4db116b9c851649df38fcdfad6ead23d946545374b26c`.
Passed 21/24. First failure level 3 (silent): `honest` -> `HH W AH N S T` (ok).
The stress file was not used for fitting and was not rewritten.

## 2026-12-08T23:17:53Z reservoir stress

Mode `cybernetic_reservoir` on frozen `data/stress/stress.jsonl` sha256 `f6d9e2edffb29d955fd4db116b9c851649df38fcdfad6ead23d946545374b26c`.
Passed 14/24. First failure: level 1 typo `happyness` -> `happy+ness` (ok).
The stress file was not used for fitting and was not rewritten.

## 2026-12-08T23:18:37Z cybernetic stress

Mode `cybernetic_v1` on frozen `data/stress/stress.jsonl` sha256 `f6d9e2edffb29d955fd4db116b9c851649df38fcdfad6ead23d946545374b26c`.
Passed 21/24. First failure level 3 (silent): `honest` -> `HH W AH N S T` (ok).
The stress file was not used for fitting and was not rewritten.

## 2026-12-08T23:59:42Z cybernetic stress

Mode `cybernetic_v1` on frozen `data/stress/stress.jsonl` sha256 `f6d9e2edffb29d955fd4db116b9c851649df38fcdfad6ead23d946545374b26c`.
Passed 21/24. First failure level 3 (silent): `honest` -> `HH W AH N S T` (ok).
The stress file was not used for fitting and was not rewritten.
