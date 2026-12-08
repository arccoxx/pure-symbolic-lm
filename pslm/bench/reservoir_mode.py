"""Held-out scoring for the reservoir readout. CPU only. No torch.

The headline specification is the first row of `SWEEP`, fixed in source
before this function runs. Later rows are scored and returned. They are not
promoted if they score higher.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from pslm.bench.scoring import similarity
from pslm.core.engine import Engine
from pslm.hal.backend import Backend
from pslm.reservoir.artifact import append_record, artifact_path, dump_record
from pslm.reservoir.combine import combine
from pslm.reservoir.readout import ReservoirModel, miss_counts
from pslm.reservoir.session import fit_reservoir
from pslm.reservoir.substrate import SWEEP, Reservoir, constants
from pslm.selfsup.corpus import (
    Corpus,
    append_ledger,
    build_samples,
    corpus_sha,
    exclusion_shas,
    load_excluded,
    read_ledger,
    source_file_shas,
    split_reserve,
)
from pslm.stress.eval import acceptable, first_failure, fixture_engine

_TASKS = ("spelling-to-sound", "word-composition", "phrasebook", "ontology")


def evaluate(root: Path, heldout: list[dict], repeats: int) -> dict:
    started = time.perf_counter()
    banned = load_excluded(root) | exclusion_shas(heldout)
    samples = [sample for sample in build_samples(root, banned) if sample.input_sha not in banned]
    training, reserve = split_reserve(samples)
    ledger_path = root / "data" / "self_supervised" / "witness_ledger.jsonl"
    corpus = Corpus(training, reserve, read_ledger(ledger_path))
    corpus.bind_exclusions(banned)
    rotation = 0
    if corpus.ledger:
        rotation = max(int(row.get("rotation", 0)) for row in corpus.ledger) + 1
    witnesses = corpus.draw_witnesses(rotation)
    engine = Engine(root / "data" / "stack")
    stress_engine, _fixture = fixture_engine(root / "data" / "stack")
    stress_sha = hashlib.sha256((root / "data" / "stress" / "stress.jsonl").read_bytes()).hexdigest()
    stress_cases = _stress_cases(root)
    backend = Backend("none", "cpu", None, "pure-python")
    from pslm.bench.run import _row

    fitted = []
    for index, spec in enumerate(SWEEP):
        reservoir = Reservoir.from_spec(spec)
        result = fit_reservoir(corpus, reservoir)
        fitted.append((index, ReservoirModel(reservoir, result), result))
    rows = []
    stress_record = None
    for index, model, result in fitted:
        per_task, committed = _heldout(engine, model, heldout)
        stress_rows = _stress(stress_engine, model, stress_cases)
        failure = first_failure(stress_rows)
        passed = sum(1 for row in stress_rows if row["passed"])
        latencies, tokens, infer_s = _latency(engine, model, heldout, repeats if index == 0 else 1)
        train_total = result.train_residual_per_epoch[0] if result.train_residual_per_epoch else 0
        train_miss = result.train_residual_per_epoch[-1] if result.train_residual_per_epoch else 0
        witness_miss, witness_total = miss_counts(model, witnesses)
        row = _row(
            "cybernetic_reservoir",
            backend,
            engine.symbolic_count,
            model.learned_parameters(),
            per_task,
            latencies,
            tokens,
            False,
            "",
            "",
        )
        row["elapsed_s"] = infer_s
        if infer_s > 0:
            row["tokens_per_second"] = tokens / infer_s
        row.update(
            _extra(
                model,
                result,
                committed,
                len(heldout),
                passed,
                len(stress_rows),
                failure,
                train_miss,
                train_total,
                witness_miss,
                witness_total,
                len(witnesses),
                rotation,
                index,
            )
        )
        rows.append(row)
        if index == 0:
            stress_record = {
                "first_failure": None if failure is None else _failure_payload(failure),
                "heldout_version": "stress-v1",
                "kind": "stress",
                "mode": "cybernetic_reservoir",
                "passed": passed,
                "sha256": stress_sha,
                "total": len(stress_rows),
            }
            append_record(artifact_path(), dump_record(model, role="headline"))
    train_elapsed = time.perf_counter() - started
    rows[0]["wall_elapsed_s"] = train_elapsed
    new_ledger = [row for row in corpus.ledger if row.get("rotation") == rotation]
    ledger_sha = append_ledger(ledger_path, new_ledger)
    provenance = {
        "corpus_sha256": corpus_sha(training + reserve),
        "kind": "reservoir-provenance",
        "ledger_sha256": ledger_sha,
        "reserve": len(reserve),
        "rotation": rotation,
        "sources": source_file_shas(root),
        "training": len(training),
        "witnesses": len(witnesses),
    }
    append_ledger(root / "data" / "self_supervised" / "provenance.jsonl", [provenance])
    headline = rows[0]
    headline["sweep_rows"] = rows[1:]
    headline["stress_record"] = stress_record
    return headline


def _heldout(engine, model, heldout: list[dict]) -> tuple[dict, int]:
    per_task = {
        task: {"correct": 0, "n": 0, "partial": 0.0, "g2p_partial": 0.0, "g2p_n": 0} for task in _TASKS
    }
    committed = 0
    for item in heldout:
        answer = combine(engine, item["task"], item["input"], model)
        output = answer["output"]
        task = item["task"]
        if task not in per_task:
            continue
        if any(step.get("layer") == "reservoir" for step in answer["trace"]):
            committed += 1
        per_task[task]["n"] += 1
        per_task[task]["partial"] += similarity(output, item["gold"])
        if output == item["gold"]:
            per_task[task]["correct"] += 1
        if task == "spelling-to-sound":
            per_task[task]["g2p_n"] += 1
            per_task[task]["g2p_partial"] += similarity(output, item["gold"])
    return per_task, committed


def _stress(engine, model, cases: list[dict]) -> list[dict]:
    scored = []
    for case in cases:
        answer = combine(engine, case["task"], case["input"], model)
        scored.append(
            {
                "expect": case.get("expect"),
                "family": case.get("family"),
                "gold": case.get("gold", ""),
                "id": case.get("id"),
                "input": case["input"],
                "level": case.get("level"),
                "output": answer["output"],
                "passed": acceptable(case, answer["output"], answer["status"]),
                "status": answer["status"],
                "task": case["task"],
                "trace": answer["trace"][:12],
            }
        )
    return scored


def _latency(engine, model, heldout: list[dict], repeats: int) -> tuple[list, int, float]:
    latencies = []
    tokens = 0
    started = time.perf_counter()
    for _ in range(max(1, repeats)):
        for item in heldout:
            t0 = time.perf_counter()
            answer = combine(engine, item["task"], item["input"], model)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            tokens += max(1, len(str(answer["output"]).split()))
    return latencies, tokens, time.perf_counter() - started


def _extra(
    model,
    result,
    committed,
    heldout_n,
    passed,
    stress_n,
    failure,
    train_miss,
    train_total,
    witness_miss,
    witness_total,
    witness_count,
    rotation,
    index,
) -> dict:
    hyp = model.reservoir.hyperparameters()
    return {
        "accepted_adjustments": result.accepted,
        "adjustments": result.accepted,
        "fitted_table_bytes": len(result.canonical_bytes()),
        "halt_reason": result.halt,
        "halt_status": result.halt,
        "headline": index == 0,
        "learned_float_parameters": 0,
        "probe_consistent": result.probe_matched,
        "readout_committed": committed,
        "readout_heldout_n": heldout_n,
        "readout_sha256": _sha(result.canonical_bytes()),
        "reservoir_bytes": len(model.reservoir.canonical_bytes()),
        "reservoir_constants": constants(),
        "reservoir_density": hyp["density"],
        "reservoir_edges": model.reservoir.edge_count(),
        "reservoir_seed": model.reservoir.seed,
        "reservoir_sha256": model.reservoir.sha256(),
        "reservoir_spectral_radius": hyp["spectral_radius"],
        "reservoir_units": model.reservoir_units(),
        "residual_after": train_miss,
        "residual_before": train_total,
        "residual_gap": _gap(witness_miss, witness_total, train_miss, train_total),
        "stress_first_failure": None if failure is None else _failure_payload(failure),
        "stress_passed": passed,
        "stress_total": stress_n,
        "sweep_index": index,
        "train_next_symbol_accuracy": _rate(train_miss, train_total),
        "train_residual_per_epoch": list(result.train_residual_per_epoch),
        "witness_count": witness_count,
        "witness_next_symbol_accuracy": _rate(witness_miss, witness_total),
        "witness_residual": witness_miss,
        "witness_rotation": rotation,
    }


def _sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _rate(misses: int, total: int):
    if not total:
        return None
    return (total - misses) / total


def _gap(witness_miss: int, witness_total: int, train_miss: int, train_total: int):
    if not witness_total or not train_total:
        return None
    return (witness_miss / witness_total) - (train_miss / train_total)


def _failure_payload(failure: dict) -> dict:
    return {
        "family": failure.get("family"),
        "gold": failure.get("gold", ""),
        "id": failure.get("id"),
        "input": failure.get("input"),
        "level": failure.get("level"),
        "output": failure.get("output"),
        "status": failure.get("status"),
        "trace": failure.get("trace"),
    }


def _stress_cases(root: Path) -> list[dict]:
    rows = []
    path = root / "data" / "stress" / "stress.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            rows.append(json.loads(line))
    return rows
