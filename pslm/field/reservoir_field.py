"""The integer readout as a discrete-domain field.

The reachable codes are finite, so the pre-argmax score is continuous in the
discrete metric. Turning the score into a symbol is :func:`pslm.field.decide.decide`,
which is not continuous. On a table that stores one next symbol per context,
that decision is the symbol the existing readout returns, including ``$`` and
``|`` as stop tokens and a missing row as abstention.
"""

from __future__ import annotations

from fractions import Fraction

from pslm.field.decide import decide
from pslm.field.field import Field, discrete_field
from pslm.reservoir.combine import combine_answer
from pslm.reservoir.readout import ReadoutModel
from pslm.selfsup.predict import Table

_ABSTAIN = "\0field-abstain"
_PRECISION = 8


def readout_score_field(model: ReadoutModel, symbol: str) -> Field:
    """Score of one next-symbol on the finite set of fitted contexts. 1 if the table stores it, else 0."""
    table = dict(model.result.choices)
    if not table:
        raise ValueError("the readout table is empty")
    mapping = {context: Fraction(1 if nxt == symbol else 0) for context, nxt in table.items()}
    return discrete_field(
        f"readout-score:{symbol}",
        mapping,
        certificate={
            "kind": "readout-score",
            "readout_sha256": model.readout_sha256(),
            "symbol": symbol,
        },
    )


def _decision_for(model: ReadoutModel, context):
    predicted = Table(model.result).predict(context)
    if predicted is None:
        return decide((), _PRECISION), None
    scores = [(predicted, Fraction(1))]
    if predicted != _ABSTAIN:
        scores.append((_ABSTAIN, Fraction(0)))
    decision = decide(scores, _PRECISION)
    if decision.status != "selected" or decision.symbol != predicted:
        return decision, None
    return decision, predicted


def field_generate(model: ReadoutModel, task: str, text: str, traces: list | None = None) -> str:
    """Same control flow as ``ReadoutModel.generate``. The next symbol comes from the decision stage."""
    raw = text.strip().lower()

    def take(context):
        decision, symbol = _decision_for(model, context)
        if traces is not None:
            traces.append(decision.as_dict())
        return symbol

    if task == "ontology":
        parts = raw.split()
        if len(parts) != 2:
            return "unknown"
        state = model.reservoir.zeros()
        state = model.reservoir.step(state, parts[0])
        state = model.reservoir.step(state, parts[1])
        nxt = take((task, model.reservoir.code(state), parts[1]))
        if nxt is None or nxt == "$":
            return "unknown"
        return nxt
    if task == "spelling-to-sound":
        prefix = tuple(raw)
        limit = 16
        joiner = " "
    elif task == "word-composition":
        prefix = tuple(raw)
        limit = 8
        joiner = "+"
    elif task == "phrasebook":
        prefix = tuple(raw.split())
        limit = 24
        joiner = " "
    else:
        return "unknown"
    symbols = list(prefix)
    symbols.append("|")
    state = model.reservoir.zeros()
    for symbol in symbols:
        state = model.reservoir.step(state, symbol)
    emitted: list[str] = []
    for _ in range(limit):
        nxt = take((task, model.reservoir.code(state), symbols[-1]))
        if nxt is None or nxt == "$" or nxt == "|":
            break
        emitted.append(nxt)
        symbols.append(nxt)
        state = model.reservoir.step(state, nxt)
    if not emitted:
        return "unknown"
    return joiner.join(emitted)


def field_answer(model: ReadoutModel, engine, task: str, text: str) -> dict:
    """``ReadoutModel.answer`` with :func:`field_generate` in place of ``generate``.

    The output string matches the readout. ``field_trace`` is the discontinuous
    stage's trace and is the only added key.
    """
    symbolic = engine.answer(task, text)
    homograph = False
    generated = "unknown"
    traces: list = []
    if task == "spelling-to-sound":
        readings = engine.homographs.get(text.strip().lower())
        homograph = bool(readings and len(readings) >= 2)
        if not homograph:
            generated = field_generate(model, task, text, traces)
    combined = combine_answer(symbolic, task, text, generated, homograph)
    combined["core"] = symbolic
    combined["reservoir"] = {
        "enabled": True,
        "learned_float_parameters": 0,
        "learned_parameters": model.learned_parameters(),
        "loaded": True,
        "readout_sha256": model.readout_sha256(),
        "reservoir_sha256": model.reservoir.sha256(),
        "reservoir_units": model.reservoir.spec.size,
    }
    combined["field_trace"] = traces
    return combined
