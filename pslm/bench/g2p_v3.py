"""Score spelling-to-sound on the 5,000-word v3 set.

    python3 -m pslm.bench.g2p_v3                      # modes that need no lexicon
    python3 -m pslm.bench.g2p_v3 --cmudict PATH       # also the learned baseline
    python3 -m pslm.bench.g2p_v3 --cmudict PATH --append

A prediction is correct when it equals any pronunciation CMUdict lists for
the word. ``unknown`` and ``contradiction`` are abstentions: they count as
wrong in ``exact`` and are left out of ``exact_when_answered``.

``--append`` adds one line per mode to ``benchmarks/g2p_v3_results.jsonl``.
That file only grows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from pslm.bench.scoring import similarity

ABSTAIN = {"unknown", "contradiction"}
NO_LEXICON_MODES = ("symbolic", "cybernetic_v1", "cybernetic_reservoir", "cybernetic_reservoir_v2", "mlp")
LEXICON_MODES = ("aligned_backoff", "joint_transducer")
LENGTH_BUCKETS = (("2-4", 2, 4), ("5-6", 5, 6), ("7-8", 7, 8), ("9+", 9, 10**6))


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_rows(path: Path | None = None) -> list[dict]:
    path = path or repo_root() / "data" / "heldout" / "g2p_v3.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def score_predictions(rows: list[dict], outputs: list[str]) -> dict:
    """Pure scoring. ``outputs[i]`` is the mode's answer for ``rows[i]``."""
    if len(rows) != len(outputs):
        raise ValueError("one output per row is required")

    def block(indices: list[int]) -> dict:
        n = len(indices)
        correct = sum(outputs[i] in rows[i]["golds"] for i in indices)
        answered = [i for i in indices if outputs[i] not in ABSTAIN]
        partial = sum(max(similarity(outputs[i], gold) for gold in rows[i]["golds"]) for i in indices)
        low, high = wilson(correct, n)
        return {
            "answered": len(answered),
            "correct": correct,
            "exact": correct / n if n else None,
            "exact_ci95": [low, high],
            "exact_when_answered": (correct / len(answered)) if answered else None,
            "n": n,
            "partial": partial / n if n else None,
        }

    everything = list(range(len(rows)))
    report = block(everything)
    report["by_stratum"] = {
        name: block([i for i in everything if rows[i]["stratum"] == name])
        for name in sorted({row["stratum"] for row in rows})
    }
    report["by_length"] = {
        label: block([i for i in everything if low <= len(rows[i]["input"]) <= high])
        for label, low, high in LENGTH_BUCKETS
    }
    return report


def _fit_reservoir(root: Path, rows: list[dict], engine, version: int = 1):
    from pslm.reservoir import benchmode as bm
    from pslm.reservoir.spec import make_spec_v2, mode_spec
    from pslm.reservoir.substrate_v2 import ReservoirV2

    banned = bm.load_excluded(root) | bm.exclusion_shas(rows)
    samples = [s for s in bm.build_samples(root, banned) if s.input_sha not in banned]
    training, reserve = bm.split_reserve(samples)
    corpus = bm.Corpus(training, reserve, bm.read_ledger(root / "data" / "self_supervised" / "witness_ledger.jsonl"))
    corpus.bind_exclusions(banned)
    if version == 2:
        reservoir = ReservoirV2.generate(make_spec_v2(48, 0))
    else:
        reservoir = bm.Reservoir.generate(mode_spec("cybernetic_reservoir"))
    model = bm.fit_readout(corpus, reservoir)
    return model, len(model.readout_bytes())


def build_predictor(mode: str, rows: list[dict], cmudict: Path | None):
    """Return ``(predict(word) -> str, info)`` for one mode."""
    from pslm.core.engine import Engine

    root = repo_root()
    engine = Engine()
    info: dict = {"learned_parameters": 0, "fitted_on": "nothing"}
    if mode == "symbolic":
        return (lambda word: engine.answer("spelling-to-sound", word)["output"]), info
    if mode == "cybernetic_v1":
        from pslm.core.cybernetic import latest_fitted

        fitted = latest_fitted()
        if fitted is None:
            raise SystemExit("no fitted cybernetic table in data/cybernetic/tables.jsonl")
        info["fitted_on"] = "data/train/cybernetic_train.jsonl (last record in data/cybernetic/tables.jsonl)"
        return (lambda word: fitted.answer(engine, "spelling-to-sound", word)["output"]), info
    if mode == "cybernetic_reservoir":
        model, size = _fit_reservoir(root, rows, engine)
        info["fitted_on"] = "stack sequences, v3 inputs excluded"
        info["learned_parameters"] = model.learned_parameters()
        info["fitted_table_bytes"] = size
        return (lambda word: model.answer(engine, "spelling-to-sound", word)["output"]), info
    if mode == "cybernetic_reservoir_v2":
        model, size = _fit_reservoir(root, rows, engine, version=2)
        info["fitted_on"] = "stack sequences, v3 inputs excluded; substrate_v2 (fading memory)"
        info["fitted_table_bytes"] = size
        info["learned_parameters"] = model.learned_parameters()
        info["reservoir_sha256"] = model.reservoir.sha256()
        return (lambda word: model.answer(engine, "spelling-to-sound", word)["output"]), info
    if mode == "mlp":
        from pslm.baselines.mlp import MLPBaseline

        train = [json.loads(line) for line in (root / "data/train/train_v2.jsonl").read_text().splitlines() if line]
        mlp = MLPBaseline("cpu")
        mlp.fit(train)
        info["learned_parameters"] = mlp.parameter_count()
        info["fitted_on"] = "data/train/train_v2.jsonl (320 spelling rows)"
        return (lambda word: mlp.predict("spelling-to-sound", word)), info
    if mode == "aligned_backoff":
        if cmudict is None:
            raise SystemExit("aligned_backoff needs --cmudict")
        from pslm.baselines.aligned_backoff import AlignedBackoff
        from pslm.bench.cmu_map import load_cmudict_all

        held = {row["input"] for row in rows}
        lexicon = {word: prons[0] for word, prons in load_cmudict_all(cmudict).items() if word not in held}
        model = AlignedBackoff()
        model.fit(lexicon)
        info["learned_parameters"] = model.parameter_count()
        info["fitted_table_bytes"] = model.table_bytes()
        info["fitted_on"] = f"CMUdict primary entries minus the {len(held)} v3 words"
        info["train_words"] = model.trained_words
        info["train_words_unalignable"] = model.unalignable
        info["cmudict_sha256"] = hashlib.sha256(Path(cmudict).read_bytes()).hexdigest()
        return (lambda word: model.predict("spelling-to-sound", word)), info
    if mode == "joint_transducer":
        if cmudict is None:
            raise SystemExit("joint_transducer needs --cmudict")
        from pslm.bench.cmu_map import load_cmudict_all
        from pslm.g2p.joint import JointTransducer

        held = {row["input"] for row in rows}
        lexicon = {word: prons[0] for word, prons in load_cmudict_all(cmudict).items() if word not in held}
        model = JointTransducer()
        model.fit(lexicon)
        info["learned_parameters"] = model.parameter_count()
        info["fitted_on"] = f"CMUdict primary entries minus the {len(held)} v3 words"
        info["train_words"] = model.trained_words
        info["train_words_unalignable"] = model.unalignable
        info["order"] = model.order
        info["beam"] = model.beam
        info["arc_labels"] = len(model.labels)
        info["cmudict_sha256"] = hashlib.sha256(Path(cmudict).read_bytes()).hexdigest()
        return (lambda word: model.predict("spelling-to-sound", word)), info
    raise SystemExit(f"unknown mode {mode}")


def run_mode(mode: str, rows: list[dict], cmudict: Path | None) -> dict:
    started = time.perf_counter()
    predict, info = build_predictor(mode, rows, cmudict)
    fit_s = time.perf_counter() - started
    started = time.perf_counter()
    outputs = [predict(row["input"]) for row in rows]
    predict_s = time.perf_counter() - started
    report = score_predictions(rows, outputs)
    report.update(info)
    report["mode"] = mode
    report["fit_s"] = round(fit_s, 3)
    report["ms_per_word"] = round(1000.0 * predict_s / len(rows), 4)
    return report


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root(), capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def render(reports: list[dict]) -> str:
    lines = [
        "| mode | exact | 95% interval | common | random | partial | answered | when answered | table entries |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        low, high = r["exact_ci95"]
        when = r["exact_when_answered"]
        lines.append(
            "| {mode} | {exact:.3f} | {low:.3f} to {high:.3f} | {common:.3f} | {rand:.3f} | {partial:.3f} | {ans}/{n} | {when} | {learned} |".format(
                mode=r["mode"],
                exact=r["exact"],
                low=low,
                high=high,
                common=r["by_stratum"]["common"]["exact"],
                rand=r["by_stratum"]["random"]["exact"],
                partial=r["partial"],
                ans=r["answered"],
                n=r["n"],
                when="" if when is None else f"{when:.3f}",
                learned=r["learned_parameters"],
            )
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cmudict", default=None, help="path to cmudict.dict; enables aligned_backoff")
    parser.add_argument("--modes", default=None, help="comma-separated; default is every mode that can run")
    parser.add_argument("--append", action="store_true", help="append to benchmarks/g2p_v3_results.jsonl")
    parser.add_argument("--device-tag", default="x86-cpu")
    args = parser.parse_args(argv)
    cmudict = Path(args.cmudict) if args.cmudict else None
    if args.modes:
        modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    else:
        modes = list(NO_LEXICON_MODES) + (list(LEXICON_MODES) if cmudict else [])
    rows = load_rows()
    data_sha = hashlib.sha256((repo_root() / "data/heldout/g2p_v3.jsonl").read_bytes()).hexdigest()
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = _git_head()
    reports = []
    for mode in modes:
        report = run_mode(mode, rows, cmudict)
        report.update(
            {"commit": commit, "device_tag": args.device_tag, "g2p_v3_sha256": data_sha, "kind": "g2p_v3", "utc": utc}
        )
        reports.append(report)
    print(render(reports))
    if args.append:
        path = repo_root() / "benchmarks" / "g2p_v3_results.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
