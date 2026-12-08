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
    "symbolic+time_neurons",
    "symbolic+continuum",
    "symbolic+hyperfields",
    "symbolic+transformer",
    "mlp",
    "tiny_transformer",
    "retrieval",
    "self_supervised",
)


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


def score_mode(mode: str, heldout: list[dict], train: list[dict], repeats: int) -> dict:
    if mode == "torch_runtime":
        return score_torch_runtime()
    if mode == "self_supervised":
        return score_self_supervised(heldout, repeats)
    # The symbolic process must not import torch. Neural and baseline modes detect a device.
    if mode == "symbolic":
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
    if mode == "mlp":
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
    return row


def _predict(mode, item, engine, predictor):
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
        payload.update(
            {
                "commit": commit,
                "heldout_version": version,
                "hf_baseline": hf,
                "hardware": hw,
                "kind": "benchmark",
                "stack_bytes": stack_bytes(),
                "utc": utc,
            }
        )
        produced.append(payload)
    mlp_acc = next((row["accuracy"] for row in produced if row["mode"] == "mlp"), None)
    torch_rss = next((row["peak_rss_bytes"] for row in produced if row["mode"] == "torch_runtime"), None)
    for row in produced:
        if row["mode"] in {"mlp", "torch_runtime"} or row["accuracy"] is None or mlp_acc is None:
            row["accuracy_delta_vs_mlp"] = 0.0 if row["mode"] == "mlp" else None
        else:
            row["accuracy_delta_vs_mlp"] = row["accuracy"] - mlp_acc
        if row["mode"] == "symbolic":
            row["peak_rss_over_torch_bytes"] = 0
        elif torch_rss is None or row.get("peak_rss_bytes") is None:
            row["peak_rss_over_torch_bytes"] = None
        else:
            row["peak_rss_over_torch_bytes"] = row["peak_rss_bytes"] - torch_rss
    results = root / "benchmarks" / "results.jsonl"
    preface = []
    if version == "v2":
        note = maybe_supersede(results, utc, commit)
        if note is not None:
            preface.append(note)
    append_rows(results, preface + produced)
    summary = render_markdown(load_jsonl(results))
    (root / "BENCHMARKS.md").write_text(summary, encoding="utf-8")
    return produced


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES)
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
