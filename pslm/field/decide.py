"""Discontinuous field-to-symbol stage.

Argmax and threshold are not continuous operations. This module never claims
a modulus. Equal scores, and margins that do not clear the error bound, are
``unknown`` and the trace says why.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from pslm.core.trace import step
from pslm.field.arithmetic import Interval, two_pow


@dataclass(frozen=True)
class Decision:
    """A symbol, or ``unknown``. ``continuous`` is always false."""

    symbol: str
    status: str
    margin: Fraction | None
    error_bound: Fraction
    precision: int
    trace: tuple[dict, ...]
    continuous: bool = False

    def as_dict(self) -> dict:
        return {
            "continuous": self.continuous,
            "error_bound": str(self.error_bound),
            "margin": None if self.margin is None else str(self.margin),
            "precision": self.precision,
            "status": self.status,
            "symbol": self.symbol,
            "trace": list(self.trace),
        }


def _error_bound(precision: int) -> Fraction:
    return two_pow(-int(precision))


def decide(scores: tuple[tuple[str, Fraction], ...] | list[tuple[str, Fraction]], precision: int) -> Decision:
    """Argmax of exact rational scores.

    A lone symbol is selected: there is no rival to tie with. Two symbols
    whose scores differ by ``<= 2^{-precision}`` abstain.
    """
    intervals = tuple((symbol, Interval(Fraction(score), Fraction(score))) for symbol, score in scores)
    return decide_intervals(intervals, precision)


def decide_intervals(
    scores: tuple[tuple[str, Interval], ...] | list[tuple[str, Interval]],
    precision: int,
) -> Decision:
    """Argmax of enclosures. The certified margin is ``top.lo - second.hi``."""
    precision = int(precision)
    error = _error_bound(precision)
    grouped: dict[str, Interval] = {}
    for symbol, interval in scores:
        current = grouped.get(symbol)
        if current is None or interval.lo > current.lo:
            grouped[symbol] = interval
    ordered_scores = tuple(sorted((symbol, grouped[symbol]) for symbol in grouped))
    if not ordered_scores:
        trace = (
            step("field", "discontinuous:argmax", "status=empty"),
            step("field", "discontinuous:threshold", f"error={error}"),
        )
        return Decision("unknown", "empty", None, error, precision, trace)
    ranked = sorted(ordered_scores, key=lambda item: (-item[1].lo, -item[1].hi, item[0]))
    top_symbol, top = ranked[0]
    margin: Fraction | None
    if len(ranked) == 1:
        margin = None
        status = "selected"
        symbol = top_symbol
    else:
        second = ranked[1][1]
        margin = top.lo - second.hi
        if margin <= error:
            status = "tie" if margin <= 0 else "low_margin"
            symbol = "unknown"
        else:
            status = "selected"
            symbol = top_symbol
    detail = f"status={status};margin={margin};error={error};choice={symbol}"
    trace_steps = [step("field", "discontinuous:argmax", detail)]
    for name, interval in ordered_scores:
        trace_steps.append(
            step("field", f"score:{name}", f"[{interval.lo}, {interval.hi}]")
        )
    trace_steps.append(step("field", "discontinuous:threshold", f"error={error};cleared={status == 'selected'}"))
    return Decision(symbol, status, margin, error, precision, tuple(trace_steps))
