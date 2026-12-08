"""Discrete table fit. Candidates come from symbols already seen in the stream.

A context key is (task, previous symbol, current symbol). The finite candidate
set for a key is the set of symbols that actually followed that key in the
training stream. The accepted prediction is the candidate with the highest
integer count. Ties break on UTF-8 order, smaller first.

GUARD drops a key so the table abstains there. It is accepted only when
abstaining misses fewer positions than the current prediction, which is never
true while every miss costs 1, so GUARD is offered and rejected unless a
future cost model changes. REORDER is the same choice function: the majority
candidate moves ahead of the others. ADD installs that candidate when the key
had no prediction.

No candidate outside the observed next-symbols is considered.
"""

from __future__ import annotations

from dataclasses import dataclass

from pslm.selfsup.residual import magnitude, signed_residual

Context = tuple[str, str, str]
Position = tuple[Context, str]


@dataclass(frozen=True)
class FitResult:
    choices: tuple[tuple[Context, str], ...]
    audit: tuple[dict, ...]
    train_residual_per_epoch: tuple[int, ...]
    snapshots: tuple[tuple[tuple[Context, str], ...], ...]
    accepted: int
    halt: str
    probe_matched: bool
    learned_float_parameters: int = 0

    def canonical_bytes(self) -> bytes:
        lines = [f"{task}\t{prev2}\t{prev}\t{nxt}" for (task, prev2, prev), nxt in self.choices]
        return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def positions_of(task: str, symbols: tuple[str, ...]) -> list[Position]:
    found: list[Position] = []
    for index in range(len(symbols) - 1):
        prev2 = symbols[index - 1] if index else ""
        found.append(((task, prev2, symbols[index]), symbols[index + 1]))
    return found


def _counts(stream: list[Position]) -> dict[Context, dict[str, int]]:
    table: dict[Context, dict[str, int]] = {}
    for context, actual in stream:
        bucket = table.setdefault(context, {})
        bucket[actual] = bucket.get(actual, 0) + 1
    return table


def _majority(bucket: dict[str, int]) -> str:
    best_count = -1
    best = ""
    for symbol, count in bucket.items():
        if count > best_count or (count == best_count and symbol.encode("utf-8") < best.encode("utf-8")):
            best_count = count
            best = symbol
    return best


def total_residual(choices: dict[Context, str], stream: list[Position]) -> int:
    total = 0
    for context, actual in stream:
        total += magnitude(signed_residual(choices.get(context), actual))
    return total


def _probe_matches(choices: dict[Context, str], probe: list[Position]) -> bool:
    return all(choices.get(context) == actual for context, actual in probe)


def unambiguous_probe(stream: list[Position], limit: int = 64) -> list[Position]:
    """Positions whose context has only one observed next symbol.

    A deterministic table can match these. A context with two different
    successors cannot be matched at every position, so it is not a probe.
    """

    counts = _counts(stream)
    probe: list[Position] = []
    seen: set[Context] = set()
    for context, actual in stream:
        if context in seen:
            continue
        if len(counts[context]) != 1:
            continue
        seen.add(context)
        probe.append((context, actual))
        if len(probe) >= limit:
            break
    return probe


def fit_stream(stream: list[Position], probe: list[Position], *, budget: int = 100000, max_epochs: int = 4) -> FitResult:
    """Accept discrete edits only when the non-negative residual falls.

    Halt with ``fixed_point`` when an epoch accepts nothing and every probe
    position matches. Halt with ``budget_exhausted`` when the acceptance
    budget or the epoch budget runs out first, including the case where no
    candidate can decrease the residual but the probe still fails.
    """

    if budget < 0:
        raise ValueError("budget must be a non-negative integer")
    counts = _counts(stream)
    choices: dict[Context, str] = {}
    audit: list[dict] = []
    epochs: list[int] = []
    snapshots: list[tuple[tuple[Context, str], ...]] = []
    accepted = 0
    halt = "budget_exhausted"
    # Residual of the empty table: every position with a successor is a miss.
    running = len(stream)
    epochs.append(running)
    snapshots.append(_freeze(choices))
    for _epoch in range(max_epochs):
        epoch_accepts = 0
        for context in sorted(counts, key=lambda item: (item[0], item[1].encode("utf-8"), item[2].encode("utf-8"))):
            if accepted >= budget:
                epochs.append(running)
                snapshots.append(_freeze(choices))
                return _result(choices, audit, epochs, snapshots, accepted, "budget_exhausted", probe)
            proposed = _majority(counts[context])
            current = choices.get(context)
            if current == proposed:
                continue
            # Candidates are only the observed successors. GUARD (delete) is
            # considered and kept only if it lowers the residual. With a unit
            # cost per miss it never does, because abstaining misses every
            # position of the key. REORDER/ADD install the majority.
            before = _key_errors(counts[context], current)
            after = _key_errors(counts[context], proposed)
            if after >= before:
                continue
            running += after - before
            if running < 0:
                raise RuntimeError("residual went negative")
            choices[context] = proposed
            accepted += 1
            epoch_accepts += 1
            audit.append(
                {
                    "actual_majority": proposed,
                    "context": list(context),
                    "kind": "add" if current is None else "reorder",
                    "residual_after": running,
                    "residual_before": running - (after - before),
                    "step": accepted,
                }
            )
        epochs.append(running)
        snapshots.append(_freeze(choices))
        matched = _probe_matches(choices, probe)
        if epoch_accepts == 0 and matched:
            halt = "fixed_point"
            break
        if epoch_accepts == 0 and not matched:
            halt = "budget_exhausted"
            break
    else:
        halt = "fixed_point" if _probe_matches(choices, probe) and accepted <= budget else "budget_exhausted"
        if _probe_matches(choices, probe) and accepted < budget:
            halt = "fixed_point"
    return _result(choices, audit, epochs, snapshots, accepted, halt, probe)


def _key_errors(bucket: dict[str, int], predicted: str | None) -> int:
    total = sum(bucket.values())
    if predicted is None:
        return total
    return total - bucket.get(predicted, 0)


def _freeze(choices: dict[Context, str]) -> tuple[tuple[Context, str], ...]:
    return tuple(sorted(choices.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])))


def _result(choices, audit, epochs, snapshots, accepted, halt, probe) -> FitResult:
    return FitResult(
        choices=_freeze(choices),
        audit=tuple(audit),
        train_residual_per_epoch=tuple(epochs),
        snapshots=tuple(snapshots),
        accepted=accepted,
        halt=halt,
        probe_matched=_probe_matches(choices, probe),
        learned_float_parameters=0,
    )
