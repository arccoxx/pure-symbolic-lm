"""CPU scoring for the reservoir readout. Training uses the stack stream only."""

from __future__ import annotations

import time
from pathlib import Path

from pslm.bench.scoring import similarity
from pslm.core.engine import Engine
from pslm.reservoir.readout import drive_positions, fit_readout
from pslm.selfsup.predict import Table
from pslm.selfsup.residual import magnitude, signed_residual
from pslm.reservoir.substrate import Reservoir, ReservoirSpec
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


def _score_sequences(model, samples) -> tuple[float | None, int, int]:
    correct = 0
    total = 0
    residual = 0
    table = Table(model.result)
    for sample in samples:
        for context, actual in drive_positions(model.reservoir, sample.task, sample.symbols):
            total += 1
            predicted = table.predict(context)
            if predicted == actual:
                correct += 1
            residual += magnitude(signed_residual(predicted, actual))
    if total == 0:
        return None, residual, total
    return correct / total, residual, total


def evaluate(root: Path, heldout: list[dict], repeats: int, spec: ReservoirSpec, engine: Engine | None = None) -> dict:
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
    reservoir = Reservoir.generate(spec)
    before = reservoir.substrate_bytes()
    model = fit_readout(corpus, reservoir)
    if reservoir.substrate_bytes() != before:
        raise RuntimeError("reservoir substrate changed during readout fitting")
    fit_elapsed = time.perf_counter() - started
    scorer = engine if engine is not None else Engine(root / "data" / "stack")
    per_task = {
        task: {"correct": 0, "n": 0, "partial": 0.0, "g2p_partial": 0.0, "g2p_n": 0}
        for task in ("spelling-to-sound", "word-composition", "phrasebook", "ontology")
    }
    for item in heldout:
        output = model.answer(scorer, item["task"], item["input"])["output"]
        task = item["task"]
        if task not in per_task:
            continue
        per_task[task]["n"] += 1
        per_task[task]["partial"] += similarity(output, item["gold"])
        if output == item["gold"]:
            per_task[task]["correct"] += 1
        if task == "spelling-to-sound":
            per_task[task]["g2p_n"] += 1
            per_task[task]["g2p_partial"] += similarity(output, item["gold"])
    latencies = []
    tokens = 0
    infer_started = time.perf_counter()
    for _ in range(max(1, repeats)):
        for item in heldout:
            t0 = time.perf_counter()
            output = model.answer(scorer, item["task"], item["input"])["output"]
            latencies.append((time.perf_counter() - t0) * 1000.0)
            tokens += max(1, len(str(output).split()))
    infer_elapsed = time.perf_counter() - infer_started
    train_acc, train_residual, train_positions = _score_sequences(model, corpus.training_stream())
    witness_acc, witness_residual, witness_positions = _score_sequences(model, witnesses)
    gap = None
    if train_positions and witness_positions:
        gap = (witness_residual / witness_positions) - (train_residual / train_positions)
    accuracy_gap = None
    if train_acc is not None and witness_acc is not None:
        accuracy_gap = train_acc - witness_acc
    stress_engine, _fixture = fixture_engine(root / "data" / "stack")
    stress_rows = []
    stress_path = root / "data" / "stress" / "stress.jsonl"
    if stress_path.exists():
        import json

        for line in stress_path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            answer = model.answer(stress_engine, row["task"], row["input"])
            stress_rows.append(
                {
                    "expect": row.get("expect"),
                    "family": row.get("family"),
                    "gold": row.get("gold", ""),
                    "id": row.get("id"),
                    "input": row["input"],
                    "level": row.get("level"),
                    "output": answer["output"],
                    "passed": acceptable(row, answer["output"], answer["status"]),
                    "status": answer["status"],
                    "task": row["task"],
                }
            )
    failure = first_failure(stress_rows) if stress_rows else None
    new_ledger = [row for row in corpus.ledger if int(row.get("rotation", -1)) == rotation]
    ledger_sha = append_ledger(ledger_path, new_ledger)
    provenance = {
        "corpus_sha256": corpus_sha(training + reserve),
        "kind": "reservoir_provenance",
        "ledger_sha256": ledger_sha,
        "reserve": len(reserve),
        "reservoir_sha256": reservoir.sha256(),
        "reservoir_units": spec.size,
        "rotation": rotation,
        "seed": spec.seed,
        "sources": source_file_shas(root),
        "training": len(training),
        "witnesses": len(witnesses),
    }
    append_ledger(root / "data" / "self_supervised" / "provenance.jsonl", [provenance])
    epochs = list(model.result.train_residual_per_epoch)
    extra = {
        "accepted_adjustments": model.result.accepted,
        "adjustments": model.result.accepted,
        "alias_of": None,
        "cybernetic_generation": "reservoir",
        "fit_elapsed_s": fit_elapsed,
        "fitted_table_bytes": len(model.readout_bytes()),
        "halt_reason": model.result.halt,
        "halt_status": model.result.halt,
        "hyperparameters": spec.as_dict(),
        "learned_float_parameters": 0,
        "learned_parameters": model.learned_parameters(),
        "probe_consistent": model.result.probe_matched,
        "readout_sha256": model.readout_sha256(),
        "residual_after": epochs[-1] if epochs else None,
        "residual_before": epochs[0] if epochs else None,
        "residual_gap": gap,
        "reservoir_bytes": len(before),
        "reservoir_fixed_weights": reservoir.fixed_weight_count(),
        "reservoir_sha256": reservoir.sha256(),
        "reservoir_units": spec.size,
        "stress_first_failure": None
        if failure is None
        else {"family": failure["family"], "id": failure["id"], "level": failure["level"]},
        "stress_passed": sum(1 for row in stress_rows if row["passed"]),
        "stress_total": len(stress_rows),
        "train_next_symbol_accuracy": train_acc,
        "train_residual_final": train_residual,
        "train_residual_per_epoch": epochs,
        "witness_count": len(witnesses),
        "witness_next_symbol_accuracy": witness_acc,
        "witness_residual_final": witness_residual,
        "witness_rotation": rotation,
        "next_symbol_accuracy_gap": accuracy_gap,
    }
    return {
        "elapsed_s": infer_elapsed,
        "extra": extra,
        "latencies": latencies,
        "learned_parameters": model.learned_parameters(),
        "per_task": per_task,
        "tokens": tokens,
    }
