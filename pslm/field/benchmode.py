"""Held-out scoring for the field modes.

``field_reservoir`` answers through the discrete readout field. Its output
strings are checked against ``ReadoutModel.answer`` in the same process.

``field_continuum`` and ``field_gated`` keep a symbolic answer when the core
status is not ``ok`` or when the core has fewer than two candidates. Otherwise
the heat-kernel score enclosures are compared by the discontinuous argmax.
``field_continuum`` emits the selected candidate, or ``unknown`` when the
certified margin does not clear ``2^{-GATE_PRECISION}``. ``field_gated`` keeps
the symbolic output only when that decision selects it, and abstains otherwise.
"""

from __future__ import annotations

import time
from pathlib import Path

from pslm.bench.scoring import similarity
from pslm.core.engine import Engine
from pslm.field.arithmetic import Interval
from pslm.field.checks import PROBE_SEED, probe, probe_library
from pslm.field.decide import decide_intervals
from pslm.field.kernels import (
    NotContinuous,
    continuum_score_interval,
    refuse_hyperfield_extension,
    refuse_peak_count,
    refuse_reservoir_code_extension,
)
from pslm.field.reservoir_field import field_answer, readout_score_field

GATE_PRECISION = 8
TASKS = ("spelling-to-sound", "word-composition", "phrasebook", "ontology")
_REFUSALS = (refuse_peak_count, refuse_hyperfield_extension, refuse_reservoir_code_extension)


def _tasks() -> dict:
    return {
        task: {"correct": 0, "n": 0, "partial": 0.0, "g2p_partial": 0.0, "g2p_n": 0}
        for task in TASKS
    }


def _accumulate(per_task: dict, task: str, output: str, gold: str) -> None:
    if task not in per_task:
        return
    per_task[task]["n"] += 1
    per_task[task]["partial"] += similarity(output, gold)
    if output == gold:
        per_task[task]["correct"] += 1
    if task == "spelling-to-sound":
        per_task[task]["g2p_n"] += 1
        per_task[task]["g2p_partial"] += similarity(output, gold)


def _refusals() -> list[dict]:
    found = []
    for refuse in _REFUSALS:
        try:
            refuse()
        except NotContinuous as exc:
            found.append({"name": exc.name, "reason": exc.reason})
        else:
            raise RuntimeError(f"{refuse.__name__} returned instead of refusing a non-continuous map")
    return found


def _modulus_report(extra_fields=()) -> dict:
    report = probe_library(PROBE_SEED, trials=4, precisions=(4,))
    for field in extra_fields:
        field.check_modulus()
        part = probe(field, PROBE_SEED, 8, (4, 8))
        report["passed"] += part["passed"]
        report["total"] += part["total"]
        report["failures"].extend(part["failures"])
    if report["failures"]:
        raise RuntimeError(f"modulus check failed: {report['failures'][:3]}")
    return report


def _candidates(symbolic: dict) -> list[str]:
    found = []
    for item in symbolic.get("candidates") or []:
        if item and item != "unknown" and item not in found:
            found.append(item)
    output = symbolic.get("output")
    if output and output != "unknown" and output not in found:
        found.insert(0, output)
    return found


def gated_output(engine: Engine, task: str, text: str, mode: str, stats: bool = False):
    symbolic = engine.answer(task, text)
    output = symbolic.get("output", "unknown")
    info = {"abstained": 0, "kept": 0, "multi_candidate": 0, "switched": 0}
    if symbolic.get("status") != "ok":
        info["kept"] = 1
        return (output, info) if stats else output
    candidates = _candidates(symbolic)
    if len(candidates) <= 1:
        info["kept"] = 1
        return (output, info) if stats else output
    info["multi_candidate"] = 1
    scored = tuple((candidate, continuum_score_interval(task, candidate, GATE_PRECISION)) for candidate in candidates)
    for _name, enclosure in scored:
        if not isinstance(enclosure, Interval):
            raise TypeError("continuum score is not an interval")
    decision = decide_intervals(scored, GATE_PRECISION)
    if mode == "field_continuum":
        if decision.status == "selected":
            chosen = decision.symbol
            if chosen == output:
                info["kept"] = 1
            else:
                info["switched"] = 1
            output = chosen
        else:
            info["abstained"] = 1
            output = "unknown"
    elif decision.status == "selected" and decision.symbol == output:
        info["kept"] = 1
    else:
        info["abstained"] = 1
        output = "unknown"
    return (output, info) if stats else output


def _fit_readout(root: Path, heldout: list[dict]):
    from pslm.reservoir.readout import fit_readout
    from pslm.reservoir.spec import mode_spec
    from pslm.reservoir.substrate import Reservoir
    from pslm.selfsup.corpus import (
        Corpus,
        build_samples,
        exclusion_shas,
        load_excluded,
        read_ledger,
        split_reserve,
    )

    spec = mode_spec("cybernetic_reservoir")
    if spec is None:
        raise RuntimeError("no primary reservoir spec")
    banned = load_excluded(root) | exclusion_shas(heldout)
    samples = [sample for sample in build_samples(root, banned) if sample.input_sha not in banned]
    training, reserve = split_reserve(samples)
    ledger_path = root / "data" / "self_supervised" / "witness_ledger.jsonl"
    corpus = Corpus(training, reserve, read_ledger(ledger_path))
    corpus.bind_exclusions(banned)
    reservoir = Reservoir.generate(spec)
    before = reservoir.substrate_bytes()
    model = fit_readout(corpus, reservoir)
    if reservoir.substrate_bytes() != before:
        raise RuntimeError("reservoir substrate changed during readout fitting")
    return model


def evaluate(mode: str, root: Path, heldout: list[dict], repeats: int) -> dict:
    if mode not in {"field_reservoir", "field_continuum", "field_gated"}:
        raise ValueError(mode)
    started = time.perf_counter()
    model = None
    bit_identical = None
    checked = 0
    if mode == "field_reservoir":
        model = _fit_readout(root, heldout)
        symbols = sorted({nxt for _ctx, nxt in model.result.choices})
        symbol = symbols[0] if symbols else "$"
        modulus = _modulus_report((readout_score_field(model, symbol),))
    else:
        modulus = _modulus_report()
    fit_elapsed = time.perf_counter() - started
    engine = Engine(root / "data" / "stack")
    per_task = _tasks()
    gate_stats = {"abstained": 0, "kept_symbolic": 0, "multi_candidate": 0, "switched": 0}
    if mode == "field_reservoir":
        def predict(item, record: bool = False):
            del record
            return field_answer(model, engine, item["task"], item["input"])["output"]
    else:
        def predict(item, record: bool = False):
            output, info = gated_output(engine, item["task"], item["input"], mode, stats=True)
            if record:
                gate_stats["multi_candidate"] += info["multi_candidate"]
                gate_stats["abstained"] += info["abstained"]
                gate_stats["kept_symbolic"] += info["kept"]
                gate_stats["switched"] += info["switched"]
            return output
    for item in heldout:
        output = predict(item, record=True)
        if mode == "field_reservoir":
            baseline = model.answer(engine, item["task"], item["input"])["output"]
            checked += 1
            if output != baseline:
                raise RuntimeError(
                    f"field readout diverged on {item['task']!r} {item['input']!r}: {output!r} != {baseline!r}"
                )
        _accumulate(per_task, item["task"], output, item["gold"])
    if mode == "field_reservoir":
        bit_identical = checked == len(heldout) and checked > 0
    latencies = []
    tokens = 0
    infer_started = time.perf_counter()
    for _ in range(max(1, repeats)):
        for item in heldout:
            t0 = time.perf_counter()
            output = predict(item, record=False)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            tokens += max(1, len(str(output).split()))
    infer_elapsed = time.perf_counter() - infer_started
    refused = _refusals()
    extra = {
        "bit_identical_to_readout": bit_identical,
        "fit_elapsed_s": fit_elapsed,
        "gate_precision": GATE_PRECISION if mode != "field_reservoir" else _readout_precision(),
        "learned_float_parameters": 0,
        "modulus_checks_passed": modulus["passed"],
        "modulus_checks_total": modulus["total"],
        "gate_abstained": gate_stats["abstained"],
        "gate_kept_symbolic": gate_stats["kept_symbolic"],
        "gate_multi_candidate": gate_stats["multi_candidate"],
        "gate_switched": gate_stats["switched"],
        "refused_noncontinuous": [item["name"] for item in refused],
    }
    if model is not None:
        extra["learned_parameters"] = model.learned_parameters()
        extra["readout_sha256"] = model.readout_sha256()
        extra["reservoir_sha256"] = model.reservoir.sha256()
        extra["reservoir_units"] = model.reservoir.spec.size
    return {
        "elapsed_s": infer_elapsed,
        "extra": extra,
        "latencies": latencies,
        "learned_parameters": extra.get("learned_parameters", 0),
        "per_task": per_task,
        "tokens": tokens,
    }


def _readout_precision() -> int:
    from pslm.field.reservoir_field import _PRECISION

    return _PRECISION
