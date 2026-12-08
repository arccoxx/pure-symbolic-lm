"""Run the head-to-head benchmark and append one JSONL row per mode.

Tokens are whitespace-separated pieces of the output string. At least one token
is counted per item so an empty answer cannot divide by zero.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pslm.baselines.mlp import MLPBaseline
from pslm.baselines.retrieval import RetrievalBaseline
from pslm.baselines.transformer import TinyTransformer, hf_status
from pslm.bench.scoring import similarity
from pslm.core.engine import Engine, stack_bytes
from pslm.hal.backend import detect_backend

MODES = (
    "torch_runtime",
    "symbolic",
    "cybernetic",
    "symbolic+time_neurons",
    "symbolic+continuum",
    "symbolic+hyperfields",
    "symbolic+transformer",
    "mlp",
    "tiny_transformer",
    "retrieval",
    "math",
    "self_supervised",
    "cybernetic_reservoir",
)

# The v1 discrete core stays labeled "cybernetic" on benchmark rows.
# `cybernetic_v1` is that same core, accepted by --mode, and is not a second fit
# in the default suite.
MODE_ALIASES = {"cybernetic_v1": "cybernetic"}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            rows.append(json.loads(line))
    return rows


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def hardware(device_tag: str) -> dict:
    info = {
        "device_tag": device_tag,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        models = [
            line.split(":", 1)[1].strip()
            for line in cpuinfo.read_text(errors="replace").splitlines()
            if line.startswith("model name")
        ]
        info["cpu_model"] = models[0] if models else ""
        info["cpu_threads"] = len(models)
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(errors="replace").splitlines():
            if line.startswith("MemTotal"):
                info["mem_total_kib"] = int(line.split()[1])
    return info


def score_torch_runtime() -> dict:
    """Peak RSS of importing torch, with no symbolic stack and no substrate."""
    skipped = False
    reason = ""
    try:
        import torch

        torch.zeros(8)
        backend = detect_backend("cpu")
    except Exception as exc:  # noqa: BLE001
        skipped = True
        reason = f"torch not installed ({exc.__class__.__name__})"
        from pslm.hal.backend import Backend

        backend = Backend("none", "cpu", None, "pure-python", warning=reason)
    row = _row("torch_runtime", backend, _empty_symbolic(), 0, {}, [], 0, skipped, reason, "")
    return row


def score_reservoir(heldout: list[dict], repeats: int) -> dict:
    """Fixed reservoir, trained readout. Does not import torch."""
    from pslm.bench.reservoir_mode import evaluate

    return evaluate(repo_root(), heldout, repeats)


def score_self_supervised(heldout: list[dict], repeats: int) -> dict:
    """CPU-only discrete fit. Does not read train gold and does not import torch."""
    from pslm.hal.backend import Backend
    from pslm.selfsup.benchmode import evaluate

    backend = Backend("none", "cpu", None, "pure-python")
    engine = Engine()
    report = evaluate(repo_root(), heldout, repeats)
    row = _row(
        "self_supervised",
        backend,
        engine.symbolic_count,
        0,
        report["per_task"],
        report["latencies"],
        report["tokens"],
        False,
        "",
        "",
    )
    row["elapsed_s"] = report["elapsed_s"]
    if report["elapsed_s"] > 0:
        row["tokens_per_second"] = report["tokens"] / report["elapsed_s"]
    row["learned_parameters"] = 0
    row.update(report["extra"])
    return row


def _empty_symbolic() -> dict:
    try:
        return {"learned_parameters": 0, "stack_bytes": stack_bytes()}
    except Exception:
        return {"learned_parameters": 0, "stack_bytes": None}


def append_dated_section(path: Path, section: str) -> None:
    """Append text. Existing bytes stay the prefix."""
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    if section and not section.startswith("\n"):
        section = "\n" + section
    if section and not section.endswith("\n"):
        section += "\n"
    path.write_text(existing + section, encoding="utf-8")


def score_math(repeats: int) -> dict:
    from pslm.hal.backend import Backend
    from pslm.math.chomsky import Library, classify

    library = Library.load()
    rows = load_jsonl(repo_root() / "data" / "math" / "tier_labels.jsonl")
    correct = 0
    for row in rows:
        got = classify(row["input"], library)
        if got["tier"] == row["gold_tier"] and got["grammar"] == row["gold_grammar"]:
            correct += 1
    latencies = []
    tokens = 0
    started = time.perf_counter()
    for _ in range(max(1, repeats)):
        for row in rows:
            t0 = time.perf_counter()
            got = classify(row["input"], library)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            tokens += max(1, len(str(got["tier"]).split()))
    elapsed = time.perf_counter() - started
    backend = Backend("none", "cpu", None, "pure-python")
    per_task = {
        task: {"correct": 0, "n": 0, "partial": 0.0, "g2p_partial": 0.0, "g2p_n": 0}
        for task in ("spelling-to-sound", "word-composition", "phrasebook", "ontology")
    }
    row = _row("math", backend, _empty_symbolic(), 0, per_task, latencies, tokens, False, "", "")
    accuracy = (correct / len(rows)) if rows else None
    row["accuracy"] = accuracy
    row["elapsed_s"] = elapsed
    row["learned_parameters"] = 0
    row["partial_credit"] = None
    row["tier_accuracy"] = accuracy
    row["tier_correct"] = correct
    row["tier_n"] = len(rows)
    if elapsed > 0:
        row["tokens_per_second"] = tokens / elapsed
    return row


def score_mode(mode: str, heldout: list[dict], train: list[dict], repeats: int) -> dict:
    if mode == "torch_runtime":
        return score_torch_runtime()
    if mode == "math":
        return score_math(repeats)
    if mode == "self_supervised":
        return score_self_supervised(heldout, repeats)
    if mode == "cybernetic_reservoir":
        return score_reservoir(heldout, repeats)
    # The symbolic process must not import torch. Neural and baseline modes detect a device.
    if mode in {"symbolic", "cybernetic", "cybernetic_v1"}:
        from pslm.hal.backend import Backend

        backend = Backend("none", "cpu", None, "pure-python")
    else:
        backend = detect_backend(os.environ.get("PSLM_DEVICE", "auto"))
    engine = Engine()
    symbolic_count = engine.symbolic_count
    predictor = None
    skipped = False
    reason = ""
    learned = 0
    substrate = ""
    cyber_report = None
    if mode in {"cybernetic", "cybernetic_v1"}:
        from pslm.core.cybernetic import artifact_path, load_training_rows, CyberneticCore

        fitted = CyberneticCore.from_stack(engine.root)
        fitted.engine = engine
        cyber_report = fitted.fit(load_training_rows(), budget=32, artifact=artifact_path())
        predictor = fitted
        learned = 0
    elif mode == "mlp":
        predictor = MLPBaseline(os.environ.get("PSLM_DEVICE", "cpu"))
        predictor.fit(train)
        learned = predictor.parameter_count()
    elif mode == "tiny_transformer":
        predictor = TinyTransformer()
        if not predictor.available:
            skipped = True
            reason = predictor.reason
        else:
            predictor.fit(train)
            learned = predictor.parameter_count()
    elif mode == "retrieval":
        predictor = RetrievalBaseline(engine, os.environ.get("PSLM_DEVICE", "cpu"))
        predictor.fit(train)
        learned = predictor.parameter_count()
    elif mode.startswith("symbolic+"):
        substrate = mode.split("+", 1)[1]
        from pslm.neural.layer import prepare

        predictor = prepare(substrate, os.environ.get("PSLM_DEVICE", "auto"), engine, train)
        learned = predictor.parameter_count() + len(predictor.ranker.weights)
    per_task = {
        task: {"correct": 0, "n": 0, "partial": 0.0, "g2p_partial": 0.0, "g2p_n": 0}
        for task in ("spelling-to-sound", "word-composition", "phrasebook", "ontology")
    }
    latencies = []
    tokens = 0
    if skipped:
        return _row(mode, backend, symbolic_count, learned, per_task, latencies, tokens, skipped, reason, substrate)
    # Accuracy pass.
    for item in heldout:
        output = _predict(mode, item, engine, predictor)
        task = item["task"]
        per_task[task]["n"] += 1
        per_task[task]["partial"] += similarity(output, item["gold"])
        if output == item["gold"]:
            per_task[task]["correct"] += 1
        if task == "spelling-to-sound":
            per_task[task]["g2p_n"] += 1
            per_task[task]["g2p_partial"] += similarity(output, item["gold"])
    # Timed pass. Repeating the held-out list measures latency, not accuracy.
    started = time.perf_counter()
    for _ in range(repeats):
        for item in heldout:
            t0 = time.perf_counter()
            output = _predict(mode, item, engine, predictor)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            tokens += max(1, len(output.split()))
    elapsed = time.perf_counter() - started
    row = _row(mode, backend, symbolic_count, learned, per_task, latencies, tokens, False, "", substrate)
    row["elapsed_s"] = elapsed
    if elapsed > 0:
        row["tokens_per_second"] = tokens / elapsed
    if cyber_report is not None:
        row["adjustments"] = cyber_report["adjustment_count"]
        row["fitted_table_bytes"] = cyber_report["fitted_table_bytes"]
        row["halt_status"] = cyber_report["status"]
        row["learned_parameters"] = 0
        row["probe_consistent"] = cyber_report["probe_consistent"]
        row["residual_after"] = cyber_report["residual_after"]
        row["residual_before"] = cyber_report["residual_before"]
        if mode == "cybernetic":
            row["alias"] = "cybernetic_v1"
        else:
            row["alias_of"] = "cybernetic"
    return row


def _predict(mode, item, engine, predictor):
    if mode in {"cybernetic", "cybernetic_v1"}:
        return predictor.answer(engine, item["task"], item["input"])["output"]
    if mode in {"mlp", "tiny_transformer", "retrieval"}:
        return predictor.predict(item["task"], item["input"])
    core = engine.answer(item["task"], item["input"])
    if mode == "symbolic" or predictor is None:
        return core["output"]
    from pslm.neural.layer import apply_neural

    return apply_neural(core, predictor.name, substrate=predictor)["output"]


def _row(mode, backend, symbolic_count, learned, per_task, latencies, tokens, skipped, reason, substrate):
    accuracies = {}
    partials = {}
    correct = 0
    total = 0
    partial_sum = 0.0
    g2p_sum = 0.0
    g2p_n = 0
    for task, bucket in per_task.items():
        total += bucket["n"]
        correct += bucket["correct"]
        partial_sum += bucket.get("partial", 0.0)
        accuracies[task] = (bucket["correct"] / bucket["n"]) if bucket["n"] else None
        partials[task] = (bucket["partial"] / bucket["n"]) if bucket["n"] else None
        g2p_sum += bucket.get("g2p_partial", 0.0)
        g2p_n += bucket.get("g2p_n", 0)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes.
    peak = rss * 1024 if rss < 10**9 else rss
    return {
        "accuracy": (correct / total) if total else None,
        "accuracy_by_task": accuracies,
        "g2p_phoneme_similarity": (g2p_sum / g2p_n) if g2p_n else None,
        "partial_credit": (partial_sum / total) if total else None,
        "partial_credit_by_task": partials,
        "backend": backend.as_dict(),
        "elapsed_s": 0.0,
        "learned_parameters": learned,
        "mode": mode,
        "peak_rss_bytes": peak,
        "skipped": skipped,
        "skip_reason": reason,
        "stack_bytes": symbolic_count["stack_bytes"],
        "substrate": substrate,
        "symbolic_parameters": symbolic_count,
        "latency_ms_p50": percentile(latencies, 0.50) if latencies else None,
        "latency_ms_p95": percentile(latencies, 0.95) if latencies else None,
        "tokens": tokens,
        "tokens_per_second": None,
    }


def render_markdown(rows: list[dict]) -> str:
    lines = [
        "# Benchmarks",
        "",
        "Append-only. Each run adds lines to `benchmarks/results.jsonl` and this file is regenerated from that log.",
        "CI runs the suite on every push. It does not commit back onto the pull-request branch (that would retrigger itself).",
        "The appended CI line is pushed to the `benchmark-log` branch. Local runs append on the working branch.",
        "A Raspberry Pi is `scripts/bench_platform.sh raspberry-pi`. The device tag is recorded; this sandbox is not a Pi.",
        "",
        "Symbolic parameters are rules, roots, phrases, definitions, descriptions, and edges. Learned parameters are MLP weights, transformer weights, or the small neural readout. The core's learned count is 0.",
        "Rows whose `heldout_version` is missing or v1 used NRL's own pronunciation as gold. A supersede record explains that. v2 gold is CMUdict mapped onto the NRL alphabet (`data/phoneme_map.json`).",
        "Exact accuracy is full-string match. Partial credit is 1 minus token edit distance over the longer string. `g2p sim` is that partial credit on spelling-to-sound only.",
        "The neural layer ranks alternative rule candidates; it does not invent a pronunciation outside that list. `symbolic+transformer` re-ranks only a same-span rule tie and otherwise repeats the core. `torch_runtime` is torch's RSS with no stack loaded.",
        "The MLP and tiny transformer emit task tokens (phonemes, morpheme pieces, or a train label). `retrieval` answers phrasebook and ontology from the same stack and uses the MLP for the other tasks.",
        "DistilGPT2 is not downloaded.",
        "",
        "| utc | set | mode | accuracy | partial | g2p sim | vs MLP | learned | p50 ms | tok/s | peak RSS | RSS over torch | note |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        if row.get("kind") != "benchmark":
            continue
        acc = row.get("accuracy")
        delta = row.get("accuracy_delta_vs_mlp")
        lines.append(
            "| {utc} | {version} | {mode} | {acc} | {partial} | {g2p} | {delta} | {learned} | {p50} | {tps} | {rss} | {over} | {note} |".format(
                utc=row.get("utc", ""),
                version=row.get("heldout_version") or "v1",
                mode=row.get("mode", ""),
                acc="" if acc is None else f"{acc:.3f}",
                partial="" if row.get("partial_credit") is None else f"{row['partial_credit']:.3f}",
                g2p="" if row.get("g2p_phoneme_similarity") is None else f"{row['g2p_phoneme_similarity']:.3f}",
                delta="" if delta is None else f"{delta:+.3f}",
                learned=row.get("learned_parameters", ""),
                p50="" if row.get("latency_ms_p50") is None else f"{row['latency_ms_p50']:.3f}",
                tps="" if row.get("tokens_per_second") is None else f"{row['tokens_per_second']:.1f}",
                rss=row.get("peak_rss_bytes", ""),
                over="" if row.get("peak_rss_over_torch_bytes") is None else row.get("peak_rss_over_torch_bytes"),
                note=(row.get("skip_reason") or "").replace("|", "/"),
            )
        )
    lines.extend(["", "## Superseded runs", ""])
    notes = [row for row in rows if row.get("kind") == "supersede"]
    if not notes:
        lines.append("None.")
    for row in notes:
        lines.append(f"- {row.get('utc')}: {row.get('reason')}")
    lines.extend(["", "## Per platform", "", "| device tag | machine | modes | best symbolic tok/s | MLP tok/s |", "| --- | --- | --- | ---: | ---: |"])
    grouped: dict[str, list] = {}
    for row in rows:
        if row.get("kind") != "benchmark":
            continue
        tag = row.get("hardware", {}).get("device_tag", "")
        grouped.setdefault(tag, []).append(row)
    for tag, group in grouped.items():
        machine = group[-1].get("hardware", {}).get("machine", "")
        sym = [r.get("tokens_per_second") or 0 for r in group if r.get("mode") == "symbolic"]
        mlp = [r.get("tokens_per_second") or 0 for r in group if r.get("mode") == "mlp"]
        lines.append(
            f"| {tag} | {machine} | {len(group)} | {max(sym) if sym else ''} | {max(mlp) if mlp else ''} |"
        )
    lines.append("")
    lines.extend(_self_supervised_section(rows))
    return "\n".join(lines)


def _self_supervised_section(rows: list[dict]) -> list[str]:
    found = [row for row in rows if row.get("mode") == "self_supervised" and row.get("kind") == "benchmark"]
    if not found:
        return []
    lines = ["## Self-supervised runs", ""]
    for row in found:
        lines.append(f"### {row.get('utc', '')}")
        lines.append("")
        lines.append(
            "Self-supervised mode on held-out v2. The frozen symbolic rows above are unchanged. "
            f"Halt `{row.get('halt_reason')}`. Accepted adjustments {row.get('accepted_adjustments')}. "
            f"Learned float parameters {row.get('learned_parameters')}. "
            f"Fitted table {row.get('fitted_table_bytes')} bytes. "
            f"Witness next-symbol accuracy {row.get('witness_next_symbol_accuracy')}. "
            f"Train next-symbol accuracy {row.get('train_next_symbol_accuracy')}. "
            f"Train-witness residual gap {row.get('residual_gap')}. "
            f"Stress first failure: {row.get('stress_first_failure')}. "
            f"CPU {row.get('hardware', {}).get('cpu_model', '')}."
        )
        lines.append("")
    return lines


def append_rows(path: Path, new_rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in new_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def check_prefix(path: Path) -> None:
    current = path.read_bytes() if path.exists() else b""
    rel = path.resolve().relative_to(repo_root()).as_posix()
    show = subprocess.run(
        ["git", "show", f"HEAD:{rel}"],
        cwd=repo_root(),
        capture_output=True,
    )
    if show.returncode != 0:
        return
    old = show.stdout
    if not current.startswith(old):
        raise SystemExit(f"prefix check failed for {path}")


def check_size_log_untouched() -> None:
    path = repo_root() / "benchmarks" / "size_measurements.jsonl"
    current = path.read_bytes()
    show = subprocess.run(
        ["git", "show", "HEAD:benchmarks/size_measurements.jsonl"],
        cwd=repo_root(),
        capture_output=True,
    )
    if show.returncode != 0:
        raise SystemExit("size measurement log missing from HEAD")
    if current != show.stdout:
        raise SystemExit("benchmarks/size_measurements.jsonl was modified")


def _git_head() -> str:
    out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root(), text=True)
    return out.strip()


def dataset_paths(version: str) -> tuple[Path, Path]:
    root = repo_root()
    if version == "v1":
        return root / "data" / "heldout" / "heldout.jsonl", root / "data" / "train" / "train.jsonl"
    return root / "data" / "heldout" / "heldout_v2.jsonl", root / "data" / "train" / "train_v2.jsonl"


def maybe_supersede(path: Path, utc: str, commit: str) -> dict | None:
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if '"supersede-v1-circular-g2p"' in line:
                return None
    return {
        "commit": commit,
        "heldout_version": "v1",
        "id": "supersede-v1-circular-g2p",
        "kind": "supersede",
        "reason": (
            "v1 spelling-to-sound gold was NRL's own output, so symbolic accuracy 1.000 was circular. "
            "The MLP and tiny transformer were one closed-set classifier over whole training strings, "
            "with no task split, no phoneme inventory, no partial credit, and no access to the stack on lookup tasks. "
            "Held-out answers were therefore often impossible to emit. Those rows stay. "
            "Later rows use held-out v2 (CMUdict gold) and the fairer baselines."
        ),
        "supersedes_utc": ["2026-12-08T19:09:27Z", "2026-12-08T19:10:26Z"],
        "utc": utc,
    }


def _num(value, digits: int = 3) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def score_cybernetic_stress(root: Path, utc: str, commit: str, hw: dict) -> dict:
    """Score the frozen stress file. Does not fit and does not rewrite that file."""
    import hashlib

    from pslm.core.cybernetic import latest_fitted
    from pslm.stress.eval import acceptable, first_failure, fixture_engine

    path = root / "data" / "stress" / "stress.jsonl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cases = load_jsonl(path)
    core = latest_fitted()
    if core is None:
        raise SystemExit("cybernetic fitted table is missing")
    engine, _fixture = fixture_engine(root / "data" / "stack")
    scored = []
    for case in cases:
        answer = core.answer(engine, case["task"], case["input"])
        scored.append(
            {
                "expect": case["expect"],
                "family": case["family"],
                "gold": case.get("gold", ""),
                "id": case["id"],
                "input": case["input"],
                "level": case["level"],
                "output": answer["output"],
                "passed": acceptable(case, answer["output"], answer["status"]),
                "status": answer["status"],
                "task": case["task"],
                "trace": answer["trace"][:12],
            }
        )
    failure = first_failure(scored)
    return {
        "commit": commit,
        "first_failure": None
        if failure is None
        else {
            "family": failure["family"],
            "gold": failure["gold"],
            "id": failure["id"],
            "input": failure["input"],
            "level": failure["level"],
            "output": failure["output"],
            "status": failure["status"],
            "trace": failure["trace"],
        },
        "hardware": hw,
        "heldout_version": "stress-v1",
        "kind": "stress",
        "mode": "cybernetic",
        "passed": sum(1 for row in scored if row["passed"]),
        "sha256": digest,
        "total": len(scored),
        "utc": utc,
    }


def render_stress_section(stress: dict, utc: str) -> str:
    failure = stress.get("first_failure")
    if failure is None:
        detail = "No failure. Every stress item passed."
    else:
        detail = (
            f"First failure level {failure['level']} ({failure['family']}): "
            f"`{failure['input']}` -> `{failure['output']}` ({failure['status']})."
        )
    return "\n".join(
        [
            "",
            f"## {utc} cybernetic stress",
            "",
            f"Mode `cybernetic` on frozen `data/stress/stress.jsonl` sha256 `{stress['sha256']}`.",
            f"Passed {stress['passed']}/{stress['total']}. {detail}",
            "The stress file was not used for fitting and was not rewritten.",
            "",
        ]
    )


def render_run_section(produced: list[dict], stress: dict, hw: dict, utc: str, logged: list[dict]) -> str:
    symbolic = next(row for row in produced if row["mode"] == "symbolic")
    cyber = next(row for row in produced if row["mode"] == "cybernetic")
    math_row = next(row for row in produced if row["mode"] == "math")
    arm_rows = [
        row
        for row in logged
        if row.get("kind") == "benchmark" and (row.get("hardware") or {}).get("device_tag") == "arm-cpu"
    ]
    if arm_rows:
        arm_text = f"ARM CI rows already in the log: {len(arm_rows)}."
    else:
        arm_text = (
            "ARM CI (`ubuntu-24.04-arm`, device tag `arm-cpu`) has not produced a row in this log. "
            "Those numbers were not run. This machine is not a Raspberry Pi."
        )
    exact = cyber.get("accuracy")
    partial = cyber.get("partial_credit")
    beat = (
        exact is not None
        and partial is not None
        and exact > 0.852
        and partial > 0.950
    )
    if beat:
        claim = (
            f"Cybernetic exact {_num(exact)} and partial {_num(partial)} "
            "beat 0.852 exact / 0.950 partial."
        )
    else:
        claim = (
            "Cybernetic does not beat 0.852 exact / 0.950 partial. "
            f"This run measured exact {_num(exact)} and partial {_num(partial)}."
        )
    delta_exact = None if exact is None or symbolic.get("accuracy") is None else exact - symbolic["accuracy"]
    delta_partial = (
        None
        if partial is None or symbolic.get("partial_credit") is None
        else partial - symbolic["partial_credit"]
    )
    tasks = ("spelling-to-sound", "word-composition", "phrasebook", "ontology")
    lines = [
        "",
        f"## {utc} cybernetic core and math layer",
        "",
        f"CPU `{hw.get('cpu_model', '')}` on `{hw.get('machine', '')}` ({hw.get('device_tag', '')}). "
        "CPU only. No GPU was used. " + arm_text,
        "",
        "The cybernetic core is the comparison mode reported beside symbolic. "
        "It has 0 learned float parameters. "
        f"Fitted table {cyber.get('fitted_table_bytes')} bytes, "
        f"{cyber.get('adjustments')} accepted adjustments, halt `{cyber.get('halt_status')}`. "
        "Training residual "
        f"{cyber.get('residual_before')} -> {cyber.get('residual_after')}. "
        "The MLP baseline stays runnable (`pslm/baselines/mlp.py`); its earlier rows stay in the log as frozen history.",
        "",
        f"Symbolic exact {_num(symbolic.get('accuracy'))} partial {_num(symbolic.get('partial_credit'))}. "
        f"Cybernetic minus symbolic exact {_num(delta_exact)} partial {_num(delta_partial)}. {claim}",
        "",
        "Held-out v2 exact accuracy by task:",
        "",
        "| mode | spelling-to-sound | word-composition | phrasebook | ontology |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in produced:
        if row["mode"] in {"torch_runtime", "math"}:
            continue
        by = row.get("accuracy_by_task") or {}
        lines.append(
            "| {mode} | {s} | {w} | {p} | {o} |".format(
                mode=row["mode"],
                s=_num(by.get("spelling-to-sound")),
                w=_num(by.get("word-composition")),
                p=_num(by.get("phrasebook")),
                o=_num(by.get("ontology")),
            )
        )
    lines.extend(
        [
            "",
            "| utc | mode | exact | partial | g2p sim | vs symbolic exact | vs cybernetic | learned | fitted bytes | adjustments | halt | p50 ms | p95 ms | tok/s | peak RSS |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    sym_exact = symbolic.get("accuracy")
    for row in produced:
        acc = row.get("accuracy")
        versus_sym = None if acc is None or sym_exact is None or row["mode"] == "math" else acc - sym_exact
        lines.append(
            "| {utc} | {mode} | {acc} | {partial} | {g2p} | {dsym} | {dcy} | {learned} | {fitted} | {adj} | {halt} | {p50} | {p95} | {tps} | {rss} |".format(
                utc=row.get("utc", utc),
                mode=row["mode"],
                acc=_num(acc),
                partial=_num(row.get("partial_credit")),
                g2p=_num(row.get("g2p_phoneme_similarity")),
                dsym=_num(versus_sym),
                dcy=_num(row.get("accuracy_delta_vs_cybernetic")),
                learned=row.get("learned_parameters", ""),
                fitted=row.get("fitted_table_bytes", ""),
                adj=row.get("adjustments", ""),
                halt=row.get("halt_status", ""),
                p50=_num(row.get("latency_ms_p50")),
                p95=_num(row.get("latency_ms_p95")),
                tps=_num(row.get("tokens_per_second"), 1),
                rss=row.get("peak_rss_bytes", ""),
            )
        )
    failure = stress.get("first_failure")
    if failure is None:
        stress_line = f"Stress cybernetic passed {stress['passed']}/{stress['total']}. No failure."
    else:
        stress_line = (
            f"Stress cybernetic passed {stress['passed']}/{stress['total']}. "
            f"First failure level {failure['level']} ({failure['family']}: `{failure['input']}` -> `{failure['output']}`)."
        )
    lines.extend(
        [
            "",
            (
                f"Math-layer tier accuracy {_num(math_row.get('tier_accuracy'))} "
                f"({math_row.get('tier_correct')}/{math_row.get('tier_n')} labeled sentences). "
                f"Latency p50 {_num(math_row.get('latency_ms_p50'))} ms, "
                f"p95 {_num(math_row.get('latency_ms_p95'))} ms."
            ),
            stress_line,
            "Tasks in the held-out table: " + ", ".join(tasks) + ".",
            "",
        ]
    )
    return "\n".join(lines)


def _impl_name(row: dict) -> str:
    if row.get("skipped"):
        reason = row.get("skip_reason") or "skipped"
        return f"skipped ({reason})"
    backend = row.get("backend") or {}
    name = backend.get("backend") or ""
    detail = backend.get("detail") or ""
    if name == "torch":
        return f"torch ({detail or 'cpu'})"
    if name == "numpy":
        return "NumPy fallback"
    if name == "none":
        return "pure Python"
    return name or detail or ""


def _mode_label(mode: str) -> str:
    if mode == "cybernetic":
        return "cybernetic_v1"
    return mode


def _failure_text(failure) -> str:
    if not failure:
        return "none"
    if failure.get("input"):
        return (
            f"level {failure.get('level')} {failure.get('family')} "
            f"`{failure.get('input')}` -> `{failure.get('output')}` ({failure.get('status')})"
        )
    return f"level {failure.get('level')} {failure.get('family')} `{failure.get('id')}`"


def render_reservoir_section(produced: list[dict], sweeps: list[dict], stress: dict, hw: dict, utc: str) -> str:
    by_mode = {row["mode"]: row for row in produced}
    symbolic = by_mode["symbolic"]
    reservoir = by_mode["cybernetic_reservoir"]
    cyber = by_mode["cybernetic"]
    mlp = by_mode.get("mlp") or {}
    tiny = by_mode.get("tiny_transformer") or {}
    selfsup = by_mode.get("self_supervised") or {}
    exact = reservoir.get("accuracy")
    sym_exact = symbolic.get("accuracy")
    partial = reservoir.get("partial_credit")
    sym_partial = symbolic.get("partial_credit")
    if exact is None or sym_exact is None:
        claim = "Exact accuracy was not measured for both modes."
    elif exact < sym_exact:
        claim = f"The reservoir loses to symbolic on exact accuracy ({_num(exact)} vs {_num(sym_exact)})."
    elif exact > sym_exact:
        claim = f"The reservoir beats symbolic on exact accuracy ({_num(exact)} vs {_num(sym_exact)})."
    else:
        claim = f"The reservoir ties symbolic on exact accuracy ({_num(exact)})."
    if partial is not None and sym_partial is not None:
        if partial < sym_partial:
            claim += f" Partial credit is lower ({_num(partial)} vs {_num(sym_partial)})."
        elif partial > sym_partial:
            claim += f" Partial credit is higher ({_num(partial)} vs {_num(sym_partial)})."
        else:
            claim += f" Partial credit ties at {_num(partial)}."
    claim += (
        f" The readout committed on {reservoir.get('readout_committed')} of "
        f"{reservoir.get('readout_heldout_n')} held-out items. Abstention keeps the symbolic answer."
    )
    failure = stress.get("first_failure") if stress else reservoir.get("stress_first_failure")
    if stress and failure is None:
        stress_line = f"Stress passed {stress.get('passed')}/{stress.get('total')}. No failure."
    elif stress:
        stress_line = (
            f"Stress passed {stress.get('passed')}/{stress.get('total')}. First failure: {_failure_text(failure)}."
        )
    else:
        stress_line = "Stress was not scored."
    shown = (
        "symbolic",
        "cybernetic",
        "cybernetic_reservoir",
        "self_supervised",
        "mlp",
        "tiny_transformer",
    )
    lines = [
        "",
        f"## {utc} reservoir core",
        "",
        f"CPU `{hw.get('cpu_model', '')}` on `{hw.get('machine', '')}` ({hw.get('device_tag', '')}). "
        "CPU only. The reservoir is an integer echo-state map: fixed random weights, saturation, "
        "and a rational spectral-radius scale. Only the readout is trained, by the residual loop in `pslm.selfsup`.",
        "",
        "Mode `cybernetic` is the v1 discrete core. Alias `cybernetic_v1` "
        "(`CyberneticV1` is `CyberneticCore`, and `--mode cybernetic_v1` runs that scorer). "
        "Old rows keep the label `cybernetic`. This section prints that row as `cybernetic_v1`. "
        "The new mode is `cybernetic_reservoir`. "
        f"MLP implementation: {_impl_name(mlp)}. Tiny transformer: {_impl_name(tiny)}.",
        "",
        claim,
        "",
        "Held-out v2, headline reservoir "
        f"(size {reservoir.get('reservoir_units')}, density {reservoir.get('reservoir_density')}, "
        f"spectral radius {reservoir.get('reservoir_spectral_radius')}, seed {reservoir.get('reservoir_seed')}). "
        f"Reservoir sha256 `{reservoir.get('reservoir_sha256')}`. "
        f"Fixed reservoir {reservoir.get('reservoir_bytes')} bytes, {reservoir.get('reservoir_edges')} frozen edges. "
        f"Learned readout parameters {reservoir.get('learned_parameters')} "
        f"({reservoir.get('fitted_table_bytes')} bytes). "
        f"Halt `{reservoir.get('halt_status')}`. "
        f"Train next-symbol accuracy {_num(reservoir.get('train_next_symbol_accuracy'))}, "
        f"witness next-symbol accuracy {_num(reservoir.get('witness_next_symbol_accuracy'))}, "
        f"gap {_num(reservoir.get('residual_gap'))}. "
        f"Witness rotation {reservoir.get('witness_rotation')}, count {reservoir.get('witness_count')}.",
        "",
        stress_line,
        "",
        "| mode | exact | partial | g2p sim | spelling-to-sound | word-composition | phrasebook | ontology | learned | reservoir units | table bytes | reservoir bytes | halt | witness acc | train acc | gap | stress | p50 ms | p95 ms | tok/s | peak RSS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for mode in shown:
        row = by_mode.get(mode)
        if row is None:
            continue
        by = row.get("accuracy_by_task") or {}
        stress_cell = ""
        if mode == "cybernetic_reservoir":
            stress_cell = f"{row.get('stress_passed')}/{row.get('stress_total')}"
        elif mode == "self_supervised":
            stress_cell = _failure_text(row.get("stress_first_failure")) if row.get("stress_first_failure") else ""
        lines.append(
            "| {mode} | {acc} | {partial} | {g2p} | {s} | {w} | {p} | {o} | {learned} | {units} | {readout} | {fixed} | {halt} | {witness} | {train} | {gap} | {stress} | {p50} | {p95} | {tps} | {rss} |".format(
                mode=_mode_label(mode),
                acc=_num(row.get("accuracy")),
                partial=_num(row.get("partial_credit")),
                g2p=_num(row.get("g2p_phoneme_similarity")),
                s=_num(by.get("spelling-to-sound")),
                w=_num(by.get("word-composition")),
                p=_num(by.get("phrasebook")),
                o=_num(by.get("ontology")),
                learned=row.get("learned_parameters", ""),
                units=row.get("reservoir_units", ""),
                readout=row.get("fitted_table_bytes", ""),
                fixed=row.get("reservoir_bytes", ""),
                halt=row.get("halt_status") or row.get("halt_reason") or "",
                witness=_num(row.get("witness_next_symbol_accuracy")),
                train=_num(row.get("train_next_symbol_accuracy")),
                gap=_num(row.get("residual_gap")),
                stress=stress_cell,
                p50=_num(row.get("latency_ms_p50")),
                p95=_num(row.get("latency_ms_p95")),
                tps=_num(row.get("tokens_per_second"), 1),
                rss=row.get("peak_rss_bytes", ""),
            )
        )
    lines.extend(
        [
            "",
            "Self-supervised learned parameters on this run: "
            f"{selfsup.get('learned_parameters')}. "
            f"Cybernetic v1 fitted table {cyber.get('fitted_table_bytes')} bytes, "
            f"halt `{cyber.get('halt_status')}`.",
            "",
            "Sweep rows were fixed before the run. The headline is sweep 0. "
            "A higher sweep score is reported and is not promoted.",
            "",
            "| sweep | size | density | radius | seed | exact | partial | g2p sim | learned | units | halt | witness acc | train acc | gap | stress | reservoir sha256 |",
            "| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in [reservoir] + list(sweeps):
        lines.append(
            "| {idx} | {size} | {density} | {radius} | {seed} | {acc} | {partial} | {g2p} | {learned} | {units} | {halt} | {witness} | {train} | {gap} | {stress} | `{sha}` |".format(
                idx=row.get("sweep_index"),
                size=row.get("reservoir_units"),
                density=row.get("reservoir_density"),
                radius=row.get("reservoir_spectral_radius"),
                seed=row.get("reservoir_seed"),
                acc=_num(row.get("accuracy")),
                partial=_num(row.get("partial_credit")),
                g2p=_num(row.get("g2p_phoneme_similarity")),
                learned=row.get("learned_parameters", ""),
                units=row.get("reservoir_units"),
                halt=row.get("halt_status") or "",
                witness=_num(row.get("witness_next_symbol_accuracy")),
                train=_num(row.get("train_next_symbol_accuracy")),
                gap=_num(row.get("residual_gap")),
                stress=f"{row.get('stress_passed')}/{row.get('stress_total')}",
                sha=row.get("reservoir_sha256") or "",
            )
        )
    lines.append("")
    return "\n".join(lines)


def render_reservoir_stress_section(stress: dict, utc: str) -> str:
    failure = stress.get("first_failure")
    if failure is None:
        detail = "No failure. Every stress item passed."
    else:
        detail = "First failure: " + _failure_text(failure) + "."
    return "\n".join(
        [
            "",
            f"## {utc} reservoir stress",
            "",
            f"Mode `cybernetic_reservoir` on frozen `data/stress/stress.jsonl` sha256 `{stress.get('sha256')}`.",
            f"Passed {stress.get('passed')}/{stress.get('total')}. {detail}",
            "The stress file was not used for fitting and was not rewritten.",
            "",
        ]
    )


def _stamp_benchmark(row: dict, commit: str, utc: str, hw: dict, hf: dict, version: str, mlp_acc, cyb_acc, torch_rss) -> None:
    row["commit"] = commit
    row["heldout_version"] = version
    row["hf_baseline"] = hf
    row["hardware"] = hw
    row["kind"] = "benchmark"
    row["stack_bytes"] = stack_bytes()
    row["utc"] = utc
    if row.get("mode") in {"mlp", "torch_runtime"} or row.get("accuracy") is None or mlp_acc is None:
        row["accuracy_delta_vs_mlp"] = 0.0 if row.get("mode") == "mlp" else None
    else:
        row["accuracy_delta_vs_mlp"] = row["accuracy"] - mlp_acc
    if row.get("mode") in {"math", "torch_runtime"} or row.get("accuracy") is None or cyb_acc is None:
        row["accuracy_delta_vs_cybernetic"] = None if row.get("mode") != "cybernetic" else 0.0
    else:
        row["accuracy_delta_vs_cybernetic"] = row["accuracy"] - cyb_acc
    if row.get("mode") == "symbolic":
        row["peak_rss_over_torch_bytes"] = 0
    elif torch_rss is None or row.get("peak_rss_bytes") is None:
        row["peak_rss_over_torch_bytes"] = None
    else:
        row["peak_rss_over_torch_bytes"] = row["peak_rss_bytes"] - torch_rss


def run_append(device_tag: str, repeats: int, version: str = "v2") -> list[dict]:
    root = repo_root()
    held_path, train_path = dataset_paths(version)
    heldout = load_jsonl(held_path)
    train = load_jsonl(train_path)
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = _git_head()
    hw = hardware(device_tag)
    hf = hf_status()
    produced = []
    reservoir_sweeps: list[dict] = []
    reservoir_stress = None
    for mode in MODES:
        env = os.environ.copy()
        env["PSLM_DEVICE_TAG"] = device_tag
        proc = subprocess.run(
            [sys.executable, "-m", "pslm.bench", "--mode", mode, "--repeats", str(repeats), "--heldout", version],
            cwd=root,
            capture_output=True,
            text=True,
            env=env,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.stderr or proc.stdout)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        if mode == "cybernetic_reservoir":
            reservoir_sweeps = list(payload.pop("sweep_rows", None) or [])
            reservoir_stress = payload.pop("stress_record", None)
        payload.update(
            {
                "commit": commit,
                "heldout_version": "math-tier-v1" if mode == "math" else version,
                "hf_baseline": hf,
                "hardware": hw,
                "kind": "benchmark",
                "stack_bytes": stack_bytes(),
                "utc": utc,
            }
        )
        produced.append(payload)
    mlp_acc = next((row["accuracy"] for row in produced if row["mode"] == "mlp"), None)
    cyb_acc = next((row["accuracy"] for row in produced if row["mode"] == "cybernetic"), None)
    torch_rss = next((row["peak_rss_bytes"] for row in produced if row["mode"] == "torch_runtime"), None)
    for row in produced:
        if row["mode"] in {"mlp", "torch_runtime"} or row["accuracy"] is None or mlp_acc is None:
            row["accuracy_delta_vs_mlp"] = 0.0 if row["mode"] == "mlp" else None
        else:
            row["accuracy_delta_vs_mlp"] = row["accuracy"] - mlp_acc
        if row["mode"] in {"math", "torch_runtime"} or row["accuracy"] is None or cyb_acc is None:
            row["accuracy_delta_vs_cybernetic"] = None if row["mode"] != "cybernetic" else 0.0
        else:
            row["accuracy_delta_vs_cybernetic"] = row["accuracy"] - cyb_acc
        if row["mode"] == "symbolic":
            row["peak_rss_over_torch_bytes"] = 0
        elif torch_rss is None or row.get("peak_rss_bytes") is None:
            row["peak_rss_over_torch_bytes"] = None
        else:
            row["peak_rss_over_torch_bytes"] = row["peak_rss_bytes"] - torch_rss
    for row in reservoir_sweeps:
        _stamp_benchmark(row, commit, utc, hw, hf, version, mlp_acc, cyb_acc, torch_rss)
    stress = score_cybernetic_stress(root, utc, commit, hw)
    if reservoir_stress is not None:
        reservoir_stress["commit"] = commit
        reservoir_stress["hardware"] = hw
        reservoir_stress["utc"] = utc
    results = root / "benchmarks" / "results.jsonl"
    preface = []
    if version == "v2":
        note = maybe_supersede(results, utc, commit)
        if note is not None:
            preface.append(note)
    tail = [stress]
    if reservoir_stress is not None:
        tail.append(reservoir_stress)
    append_rows(results, preface + produced + reservoir_sweeps + tail)
    prior = load_jsonl(results)
    append_dated_section(root / "BENCHMARKS.md", render_run_section(produced, stress, hw, utc, prior))
    append_dated_section(root / "STRESS_TEST.md", render_stress_section(stress, utc))
    if reservoir_stress is not None:
        append_dated_section(
            root / "BENCHMARKS.md",
            render_reservoir_section(produced, reservoir_sweeps, reservoir_stress, hw, utc),
        )
        append_dated_section(root / "STRESS_TEST.md", render_reservoir_stress_section(reservoir_stress, utc))
    return produced


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=tuple(MODES) + tuple(MODE_ALIASES))
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--check-prefix", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--heldout", default="v2", choices=["v1", "v2"])
    parser.add_argument("--device-tag", default=os.environ.get("PSLM_DEVICE_TAG", ""))
    args = parser.parse_args(argv)
    if args.check_prefix:
        check_size_log_untouched()
        check_prefix(repo_root() / "benchmarks" / "results.jsonl")
        return 0
    tag = args.device_tag or hardware("")["machine"] or "unknown"
    if args.mode:
        held_path, train_path = dataset_paths(args.heldout)
        row = score_mode(args.mode, load_jsonl(held_path), load_jsonl(train_path), args.repeats)
        row["heldout_version"] = args.heldout
        print(json.dumps(row, sort_keys=True))
        return 0
    if args.append:
        rows = run_append(tag, args.repeats, args.heldout)
        for row in rows:
            acc = row.get("accuracy")
            print(f"{row['mode']}\tacc={acc}\tdelta={row.get('accuracy_delta_vs_mlp')}\ttok_s={row.get('tokens_per_second')}")
        return 0
    parser.error("pass --mode, --append, or --check-prefix")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
