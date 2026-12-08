# Bit-string logic

The logic layer is pure Python under `pslm/core/logic`. It does not import NumPy or torch. Every result is a dict with `output`, `status`, and `trace`.

## Widths

Each proposition is one 32-bit field, high bits first:

| field | bits | shift | ids |
| --- | ---: | ---: | --- |
| predicate | 8 | 24 | 1..255 |
| subject | 12 | 12 | 1..4095 |
| object | 12 | 0 | 1..4095 |

Id 0 is reserved and is never a symbol. Subjects and objects share one entity intern table, so a word has one id in either slot. Predicates have a separate table. `bitstring` prints the packed value as 32 characters of `0` and `1`.

## Overflow

`InternTable.predicate` and `InternTable.entity` return `None` when the next id would not fit. They do not wrap and they do not keep the low bits. `pack` then returns `None`, and the caller returns `output: unknown` with a `logic:overflow` step.

## Negation and contradiction

`NOT` is the complement inside a finite domain the caller passes in. There is no complement against all 2^32 possible fields; a missing domain is `unknown` (`logic:negation-needs-domain`).

A model can list conflicting pairs. If both atoms are present, propositional, first-order, temporal, and interrogative evaluation all return `output: unknown`, `status: contradiction`, and a trace with both bit strings. An IsA cycle of length two is recorded that way by `model_from_ontology`.

## Tiers

- Propositional `AND` / `OR` / `NOT` combine truth values of packed atoms (`pslm/core/logic/propositional.py`).
- `forall` / `exists` fold those operators over a finite list of entity names (`fol.py`). An empty domain makes `forall` true and `exists` false.
- `always` / `eventually` / `until` / `next` walk a finite list of states (`temporal.py`). `next` past the last state is `unknown`. On an empty trace, `always` is true and `eventually` is false.
- Questions are patterns. A `None` slot is a variable. Misses are `unknown` (`questions.py`).

Ontology edges become packed atoms through `ontology_bridge.model_from_ontology`. The symbolic ontology traverser is unchanged.
