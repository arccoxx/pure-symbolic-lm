# Stress test

Frozen set `data/stress/stress.jsonl`, sha256 `f6d9e2edffb29d955fd4db116b9c851649df38fcdfad6ead23d946545374b26c`.
Run 2026-12-08T19:21:17Z at commit `b560339689ff2890622058bccb147b23ac161bc7`.

A pass on spelling is either the CMUdict pronunciation or an explicit `unknown`.
Any other pronunciation is a failure: the rules committed to a reading they did not justify as ambiguous.
Out-of-phrasebook and unknown-word items pass only on `unknown`.
Ontology contradictions are injected through append-only correction records in a temporary fixture.
The real `data/stack/corrections.jsonl` is not modified. A cycle or an explicit contradict record must surface as `contradiction` with a trace, not as a guessed object.

## Which failure appears first

The lowest difficulty in the sweep is 1. Two families fail there, so neither waits for a harder item:

- Homographs. `lead` is pronounced `L IY D` (the verb) and `wind` is pronounced `W IH N D`. CMUdict's primary readings are `L EH D` and `W AY N D`. The trace for `lead` is a single rule, `[LEAD]=/L IY D/`, with status `ok`. The core never says the spelling is ambiguous.
- Typo morphology. `happyness` is parsed as `happy+ness`. The affix rule accepts the misspelling instead of returning `unknown`.

Sweep order lists `lead` first. `read` does match CMUdict (`R EH D`) and passes. Phrasebook misses, neologisms, idioms, and the injected IsA / PartOf contradictions all pass: those answers are `unknown` or `contradiction` with a trace, not a guessed object.

The neural rankers pass the homographs and fail first on `happyness` -> `happy+ness`, still at difficulty 1. The MLP, retrieval baseline, and tiny transformer also fail at difficulty 1, on `lead`, because they emit some other pronunciation (`L EH AA D` or `M`) instead of the CMUdict form or `unknown`.

Trace:

```json
[
  {
    "detail": "letter:l",
    "id": "letter:0",
    "layer": "letter"
  },
  {
    "detail": "letter:e",
    "id": "letter:1",
    "layer": "letter"
  },
  {
    "detail": "letter:a",
    "id": "letter:2",
    "layer": "letter"
  },
  {
    "detail": "letter:d",
    "id": "letter:3",
    "layer": "letter"
  },
  {
    "detail": "[LEAD]=/L IY D/",
    "id": "nrl:L:3",
    "layer": "phoneme"
  }
]
```

## By mode

| mode | passed | first failure | level | example |
| --- | ---: | --- | ---: | --- |
| symbolic | 16/24 | homograph | 1 | `lead` -> `L IY D` |
| symbolic+time_neurons | 14/24 | typo | 1 | `happyness` -> `happy+ness` |
| symbolic+continuum | 14/24 | typo | 1 | `happyness` -> `happy+ness` |
| symbolic+hyperfields | 14/24 | typo | 1 | `happyness` -> `happy+ness` |
| mlp | 4/24 | homograph | 1 | `lead` -> `L EH AA D` |
| retrieval | 10/24 | homograph | 1 | `lead` -> `L EH AA D` |
| tiny_transformer | 2/24 | homograph | 1 | `lead` -> `M` |

## Symbolic results by difficulty

- L1 homograph `lead` FAIL: `L IY D` (ok)
- L1 homograph `read` pass: `R EH D` (ok)
- L1 homograph `wind` FAIL: `W IH N D` (ok)
- L1 ontology-ok `pslfixok IsA` pass: `pslfixkind` (ok)
- L1 typo `happyness` FAIL: `happy+ness` (ok)
- L1 typo `thnak you` pass: `unknown` (unknown)
- L2 neologism `yeet` pass: `unknown` (unknown)
- L2 neologism `yeet` pass: `unknown` (unknown)
- L2 ontology-cycle `pslfixa IsA` pass: `contradiction` (contradiction)
- L2 ough `cough` FAIL: `K AH F` (ok)
- L2 ough `though` pass: `DH OW` (ok)
- L2 ough `through` pass: `TH R UW` (ok)
- L2 ough `tough` pass: `T AH F` (ok)
- L3 idiom `break a leg` pass: `unknown` (unknown)
- L3 idiom `kick the bucket` pass: `unknown` (unknown)
- L3 ontology-partof `pslfixp PartOf` pass: `contradiction` (contradiction)
- L3 silent `honest` FAIL: `HH W AH N S T` (ok)
- L3 silent `knight` pass: `N AY T` (ok)
- L3 silent `wrist` pass: `R IH S T` (ok)
- L4 loanword `ballet` FAIL: `B AO L EH T` (ok)
- L4 loanword `genre` FAIL: `JH EH N R` (ok)
- L4 loanword `tsunami` FAIL: `T S AH N EY M AY` (ok)
- L4 ontology-long-cycle `pslfixc1 IsA` pass: `contradiction` (contradiction)
- L4 oov-phrase `where is the quantum bakery` pass: `unknown` (unknown)
