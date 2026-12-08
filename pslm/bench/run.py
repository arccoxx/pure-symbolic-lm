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
from pslm.baselines.transformer import TinyTransformer, hf_status
from pslm.core.engine import Engine, stack_bytes
from pslm.hal.backend import detect_backend
from pslm.settings import Settings

MODES = (
    "symbolic",
    "symbolic+time_neurons",
    "symbolic+continuum",
    "symbolic+hyperfields",
    "mlp",
    "tiny_transformer",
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


def score_mode(mode: str, heldout: list[dict], train: list[dict], repeats: int) -> dict:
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
    elif mode.startswith("symbolic+"):
        substrate = mode.split("+", 1)[1]
        from pslm.neural.registry import get_substrate

        learned = get_substrate(substrate)(backend).parameter_count()
        settings = Settings(neural_layer_enabled=True, substrate=substrate, device=os.environ.get("PSLM_DEVICE", "auto"))
    else:
        settings = Settings(neural_layer_enabled=False)
    per_task = {task: {"correct": 0, "n": 0} for task in ("spelling-to-sound", "word-composition", "phrasebook", "ontology")}
    latencies = []
    tokens = 0
    if skipped:
        return _row(mode, backend, symbolic_count, learned, per_task, latencies, tokens, skipped, reason, substrate)
    # Accuracy pass.
    for item in heldout:
        output = _predict(mode, item, engine, predictor, settings if mode != "mlp" and mode != "tiny_transformer" else None)
        task = item["task"]
        per_task[task]["n"] += 1
        if output == item["gold"]:
            per_task[task]["correct"] += 1
    # Timed pass. Repeating the held-out list measures latency, not accuracy.
    started = time.perf_counter()
    for _ in range(repeats):
        for item in heldout:
            t0 = time.perf_counter()
            output = _predict(mode, item, engine, predictor, settings if mode not in {"mlp", "tiny_transformer"} else None)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            tokens += max(1, len(output.split()))
    elapsed = time.perf_counter() - started
    row = _row(mode, backend, symbolic_count, learned, per_task, latencies, tokens, False, "", substrate)
    row["elapsed_s"] = elapsed
    if elapsed > 0:
        row["tokens_per_second"] = tokens / elapsed
    return row


def _predict(mode, item, engine, predictor, settings):
    if mode == "mlp" or mode == "tiny_transformer":
        return predictor.predict(item["task"], item["input"])
    from pslm.api import answer

    payload = answer(item["task"], item["input"], settings)
    return payload["output"]


def _row(mode, backend, symbolic_count, learned, per_task, latencies, tokens, skipped, reason, substrate):
    accuracies = {}
    correct = 0
    total = 0
    for task, bucket in per_task.items():
        total += bucket["n"]
        correct += bucket["correct"]
        accuracies[task] = (bucket["correct"] / bucket["n"]) if bucket["n"] else None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes.
    peak = rss * 1024 if rss < 10**9 else rss
    return {
        "accuracy": (correct / total) if total else None,
        "accuracy_by_task": accuracies,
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
        "G2P gold is the frozen NRL reference, not CMUdict. Phrasebook and ontology held-out items include lookups the table can answer, explicit unknowns, and flexible prompts the table was never given.",
        "Neural readouts are fixed seeded coefficients. They run on the trace and pass the core string through, so their accuracy matches the core. The MLP and tiny transformer are trained only on the train split.",
        "DistilGPT2 is not downloaded. Each row's `hf_baseline` field records that skip when transformers is absent.",
        "",
        "| utc | commit | mode | device tag | backend | accuracy | vs MLP | learned params | stack bytes | p50 ms | p95 ms | tok/s | peak RSS | note |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        if row.get("kind") != "benchmark":
            continue
        acc = row.get("accuracy")
        delta = row.get("accuracy_delta_vs_mlp")
        lines.append(
            "| {utc} | `{commit}` | {mode} | {tag} | {backend} | {acc} | {delta} | {learned} | {stack} | {p50} | {p95} | {tps} | {rss} | {note} |".format(
                utc=row.get("utc", ""),
                commit=(row.get("commit") or "")[:7],
                mode=row.get("mode", ""),
                tag=row.get("hardware", {}).get("device_tag", ""),
                backend=row.get("backend", {}).get("detail", ""),
                acc="" if acc is None else f"{acc:.3f}",
                delta="" if delta is None else f"{delta:+.3f}",
                learned=row.get("learned_parameters", ""),
                stack=row.get("stack_bytes", ""),
                p50="" if row.get("latency_ms_p50") is None else f"{row['latency_ms_p50']:.3f}",
                p95="" if row.get("latency_ms_p95") is None else f"{row['latency_ms_p95']:.3f}",
                tps="" if row.get("tokens_per_second") is None else f"{row['tokens_per_second']:.1f}",
                rss=row.get("peak_rss_bytes", ""),
                note=(row.get("skip_reason") or "").replace("|", "/"),
            )
        )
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
    return "\n".join(lines)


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


def run_append(device_tag: str, repeats: int) -> list[dict]:
    root = repo_root()
    heldout = load_jsonl(root / "data" / "heldout" / "heldout.jsonl")
    train = load_jsonl(root / "data" / "train" / "train.jsonl")
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = _git_head()
    hw = hardware(device_tag)
    hf = hf_status()
    produced = []
    for mode in MODES:
        env = os.environ.copy()
        env["PSLM_DEVICE_TAG"] = device_tag
        proc = subprocess.run(
            [sys.executable, "-m", "pslm.bench", "--mode", mode, "--repeats", str(repeats)],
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
                "hf_baseline": hf,
                "hardware": hw,
                "kind": "benchmark",
                "stack_bytes": stack_bytes(),
                "utc": utc,
            }
        )
        produced.append(payload)
    mlp_acc = next(row["accuracy"] for row in produced if row["mode"] == "mlp")
    for row in produced:
        if row["accuracy"] is None or mlp_acc is None:
            row["accuracy_delta_vs_mlp"] = None
        elif row["mode"] == "mlp":
            row["accuracy_delta_vs_mlp"] = 0.0
        else:
            row["accuracy_delta_vs_mlp"] = row["accuracy"] - mlp_acc
    results = root / "benchmarks" / "results.jsonl"
    append_rows(results, produced)
    summary = render_markdown(load_jsonl(results))
    (root / "BENCHMARKS.md").write_text(summary, encoding="utf-8")
    return produced


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--check-prefix", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device-tag", default=os.environ.get("PSLM_DEVICE_TAG", ""))
    args = parser.parse_args(argv)
    if args.check_prefix:
        check_size_log_untouched()
        check_prefix(repo_root() / "benchmarks" / "results.jsonl")
        return 0
    tag = args.device_tag or hardware("")["machine"] or "unknown"
    if args.mode:
        root = repo_root()
        row = score_mode(
            args.mode,
            load_jsonl(root / "data" / "heldout" / "heldout.jsonl"),
            load_jsonl(root / "data" / "train" / "train.jsonl"),
            args.repeats,
        )
        print(json.dumps(row, sort_keys=True))
        return 0
    if args.append:
        rows = run_append(tag, args.repeats)
        for row in rows:
            acc = row.get("accuracy")
            print(f"{row['mode']}\tacc={acc}\tdelta={row.get('accuracy_delta_vs_mlp')}\ttok_s={row.get('tokens_per_second')}")
        return 0
    parser.error("pass --mode, --append, or --check-prefix")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
