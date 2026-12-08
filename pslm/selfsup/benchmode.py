"""Held-out scoring for the self-supervised mode. CPU only."""

from __future__ import annotations

import time
from pathlib import Path

from pslm.bench.scoring import similarity
from pslm.selfsup.corpus import (
    append_ledger,
    build_samples,
    corpus_sha,
    exclusion_shas,
    load_excluded,
    read_ledger,
    source_file_shas,
    split_reserve,
)
from pslm.selfsup.corpus import Corpus
from pslm.selfsup.predict import Table
from pslm.selfsup.session import fit_corpus, train_accuracy, witness_residuals
from pslm.stress.eval import acceptable, first_failure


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
    result = fit_corpus(corpus)
    table = Table(result)
    per_task = {
        task: {"correct": 0, "n": 0, "partial": 0.0, "g2p_partial": 0.0, "g2p_n": 0}
        for task in ("spelling-to-sound", "word-composition", "phrasebook", "ontology")
    }
    for item in heldout:
        output = table.answer(item["task"], item["input"])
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
    for _ in range(repeats):
        for item in heldout:
            t0 = time.perf_counter()
            output = table.answer(item["task"], item["input"])
            latencies.append((time.perf_counter() - t0) * 1000.0)
            tokens += max(1, len(str(output).split()))
    elapsed = time.perf_counter() - started
    witness_rows = witness_residuals(result, witnesses)
    train_acc = train_accuracy(result, corpus.training_stream())
    witness_acc = train_accuracy(result, witnesses)
    train_final = result.train_residual_per_epoch[-1] if result.train_residual_per_epoch else None
    witness_final = witness_rows[-1] if witness_rows else None
    train_positions = result.train_residual_per_epoch[0] if result.train_residual_per_epoch else 0
    witness_positions = witness_rows[0] if witness_rows else 0
    gap = None
    if train_final is not None and witness_final is not None and train_positions and witness_positions:
        gap = (witness_final / witness_positions) - (train_final / train_positions)
    stress_rows = []
    stress_path = root / "data" / "stress" / "stress.jsonl"
    if stress_path.exists():
        import json

        for line in stress_path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            output = table.answer(row["task"], row["input"])
            status = "unknown" if output == "unknown" else "ok"
            stress_rows.append(
                {
                    "expect": row.get("expect"),
                    "family": row.get("family"),
                    "gold": row.get("gold", ""),
                    "id": row.get("id"),
                    "input": row["input"],
                    "level": row.get("level"),
                    "output": output,
                    "passed": acceptable(row, output, status),
                    "status": status,
                    "task": row["task"],
                }
            )
    failure = first_failure(stress_rows) if stress_rows else None
    new_ledger = [row for row in corpus.ledger if row.get("rotation") == rotation]
    ledger_sha = append_ledger(ledger_path, new_ledger)
    provenance = {
        "corpus_sha256": corpus_sha(training + reserve),
        "kind": "provenance",
        "ledger_sha256": ledger_sha,
        "reserve": len(reserve),
        "rotation": rotation,
        "sources": source_file_shas(root),
        "training": len(training),
        "witnesses": len(witnesses),
    }
    append_ledger(root / "data" / "self_supervised" / "provenance.jsonl", [provenance])
    extra = {
        "accepted_adjustments": result.accepted,
        "fitted_table_bytes": len(result.canonical_bytes()),
        "halt_reason": result.halt,
        "learned_float_parameters": result.learned_float_parameters,
        "residual_gap": gap,
        "stress_first_failure": None
        if failure is None
        else {"family": failure["family"], "id": failure["id"], "level": failure["level"]},
        "train_next_symbol_accuracy": train_acc,
        "train_residual_per_epoch": list(result.train_residual_per_epoch),
        "witness_count": len(witnesses),
        "witness_next_symbol_accuracy": witness_acc,
        "witness_residual_per_epoch": witness_rows,
        "witness_rotation": rotation,
    }
    return {
        "elapsed_s": elapsed,
        "extra": extra,
        "latencies": latencies,
        "per_task": per_task,
        "tokens": tokens,
    }
