#!/usr/bin/env python3
"""Run the adversarial sweep and append stress rows. Does not edit old benchmark lines."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from pslm.baselines.mlp import MLPBaseline
from pslm.baselines.retrieval import RetrievalBaseline
from pslm.baselines.transformer import TinyTransformer
from pslm.bench.cmu_map import load_cmudict
from pslm.bench.run import append_rows, hardware, render_markdown, repo_root
from pslm.neural.layer import apply_neural, prepare
from pslm.stress.cases import CASES
from pslm.stress.eval import acceptable, attach_gold, evaluate_symbolic, first_failure, fixture_engine


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root(), text=True).strip()


def _predict(mode: str, engine, predictor, task: str, text: str) -> tuple[str, str, list]:
    core = engine.answer(task, text)
    if mode == "symbolic":
        return core["output"], core["status"], core["trace"]
    if mode in {"mlp", "tiny_transformer", "retrieval"}:
        output = predictor.predict(task, text)
        status = "unknown" if output == "unknown" else "ok"
        if output == "contradiction":
            status = "contradiction"
        return output, status, []
    wrapped = apply_neural(core, predictor.name, substrate=predictor)
    status = wrapped["status"]
    if wrapped["output"] == "contradiction":
        status = "contradiction"
    return wrapped["output"], status, core["trace"]


def main() -> int:
    root = repo_root()
    lexicon = load_cmudict(Path("/tmp/pslm-probe/cmudict.dict"))
    cases = attach_gold(CASES, lexicon)
    frozen = root / "data" / "stress" / "stress.jsonl"
    frozen.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True) for row in cases]
    frozen.write_text("\n".join(lines) + "\n", encoding="utf-8")
    digest = hashlib.sha256(frozen.read_bytes()).hexdigest()
    (root / "data" / "stress" / "stress.sha256").write_text(digest + "  stress.jsonl\n", encoding="utf-8")

    real_corrections = (root / "data" / "stack" / "corrections.jsonl").read_bytes()
    engine, _fixture = fixture_engine(root / "data" / "stack")
    if (root / "data" / "stack" / "corrections.jsonl").read_bytes() != real_corrections:
        raise SystemExit("stress fixture wrote the real corrections log")

    train = [
        json.loads(line)
        for line in (root / "data" / "train" / "train_v2.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    predictors = {}
    predictors["mlp"] = MLPBaseline("cpu")
    predictors["mlp"].fit(train)
    predictors["retrieval"] = RetrievalBaseline(engine, "cpu")
    predictors["retrieval"].fit(train)
    transformer = TinyTransformer()
    if transformer.available:
        transformer.fit(train)
        predictors["tiny_transformer"] = transformer
    for name in ("time_neurons", "continuum", "hyperfields", "transformer"):
        predictors[name] = prepare(name, os.environ.get("PSLM_DEVICE", "auto"), engine, train)

    modes = [
        "symbolic",
        "symbolic+time_neurons",
        "symbolic+continuum",
        "symbolic+hyperfields",
        "symbolic+transformer",
        "mlp",
        "retrieval",
    ]
    if "tiny_transformer" in predictors:
        modes.append("tiny_transformer")

    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = _git_head()
    hw = hardware(os.environ.get("PSLM_DEVICE_TAG", "x86-cpu"))
    rows = []
    summaries = []
    for mode in modes:
        predictor = predictors.get(mode.split("+", 1)[-1] if mode.startswith("symbolic+") else mode)
        if mode == "symbolic":
            scored = evaluate_symbolic(engine, cases)
        else:
            scored = []
            for case in cases:
                output, status, trace = _predict(mode, engine, predictor, case["task"], case["input"])
                scored.append(
                    {
                        "expect": case["expect"],
                        "family": case["family"],
                        "gold": case.get("gold", ""),
                        "id": case["id"],
                        "input": case["input"],
                        "level": case["level"],
                        "output": output,
                        "passed": acceptable(case, output, status),
                        "status": status,
                        "task": case["task"],
                        "trace": trace[:12],
                    }
                )
        failure = first_failure(scored)
        summary = {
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
            "mode": mode,
            "passed": sum(1 for row in scored if row["passed"]),
            "sha256": digest,
            "total": len(scored),
            "utc": utc,
        }
        rows.append(summary)
        summaries.append((mode, scored, failure))
        label = "none" if failure is None else f"{failure['family']}@{failure['level']}"
        print(f"{mode}\tpassed={summary['passed']}/{summary['total']}\tfirst={label}")

    append_rows(root / "benchmarks" / "results.jsonl", rows)
    (root / "BENCHMARKS.md").write_text(
        render_markdown(
            [json.loads(line) for line in (root / "benchmarks" / "results.jsonl").read_text().splitlines() if line]
        ),
        encoding="utf-8",
    )
    _write_report(root / "STRESS_TEST.md", digest, summaries, utc, commit)
    return 0


def _write_report(path: Path, digest: str, summaries, utc: str, commit: str) -> None:
    symbolic = next(item for item in summaries if item[0] == "symbolic")
    _mode, scored, failure = symbolic
    lines = [
        "# Stress test",
        "",
        f"Frozen set `data/stress/stress.jsonl`, sha256 `{digest}`.",
        f"Run {utc} at commit `{commit}`.",
        "",
        "A pass on spelling is either the CMUdict pronunciation or an explicit `unknown`.",
        "Any other pronunciation is a failure: the rules committed to a reading they did not justify as ambiguous.",
        "Out-of-phrasebook and unknown-word items pass only on `unknown`.",
        "Ontology contradictions are injected through append-only correction records in a temporary fixture.",
        "The real `data/stack/corrections.jsonl` is not modified. A cycle or an explicit contradict record answers `unknown` with status `contradiction` and a trace of both edges, not a guessed object.",
        "",
        "## Which failure appears first",
        "",
    ]
    if failure is None:
        lines.append("The symbolic core passed every item in this set.")
    else:
        same = [
            row
            for row in scored
            if not row["passed"] and row["level"] == failure["level"]
        ]
        families = sorted({row["family"] for row in same})
        lines.append(
            f"The lowest failing difficulty is **{failure['level']}**. "
            f"Families at that threshold: {', '.join(families)}. "
            f"Sweep order lists `{failure['input']}` -> `{failure['output']}` first."
        )
        lines.append("")
        lines.append("Trace:")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(failure["trace"], indent=2, ensure_ascii=False))
        lines.append("```")
    lines.extend(["", "## By mode", "", "| mode | passed | first failure | level | example |", "| --- | ---: | --- | ---: | --- |"])
    for mode, _scored, fail in summaries:
        if fail is None:
            lines.append(f"| {mode} | {sum(1 for row in _scored if row['passed'])}/{len(_scored)} | none |  |  |")
        else:
            lines.append(
                f"| {mode} | {sum(1 for row in _scored if row['passed'])}/{len(_scored)} | {fail['family']} | {fail['level']} | `{fail['input']}` -> `{fail['output']}` |"
            )
    lines.extend(["", "## Symbolic results by difficulty", ""])
    for row in sorted(scored, key=lambda item: (item["level"], item["family"], item["id"])):
        mark = "pass" if row["passed"] else "FAIL"
        lines.append(
            f"- L{row['level']} {row['family']} `{row['input']}` {mark}: `{row['output']}` ({row['status']})"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
