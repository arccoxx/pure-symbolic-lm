"""Score adversarial items and find the lowest failing difficulty."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pslm.bench.cmu_map import load_cmudict
from pslm.core.engine import Engine
from pslm.stress.cases import CASES, CORRECTIONS


def acceptable(item: dict, output: str, status: str) -> bool:
    expect = item["expect"]
    if expect == "unknown":
        return output == "unknown" and status == "unknown"
    if expect == "contradiction":
        return output == "contradiction" and status == "contradiction"
    if expect == "gold":
        return output == item["gold"] and status == "ok"
    if expect == "cmu_or_unknown":
        return output == item["gold"] or (output == "unknown" and status == "unknown")
    return False


def fixture_engine(stack: Path) -> tuple[Engine, Path]:
    """Symlink the real stack and write corrections only in the temp directory."""
    temp = tempfile.TemporaryDirectory()
    root = Path(temp.name)
    for path in stack.iterdir():
        if path.name == "corrections.jsonl":
            continue
        os.symlink(path, root / path.name)
    lines = []
    import json

    for row in CORRECTIONS:
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True))
    (root / "corrections.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    engine = Engine(root)
    engine._fixture = temp  # keep the directory alive
    return engine, root


def attach_gold(cases: list[dict], lexicon: dict[str, str]) -> list[dict]:
    rows = []
    for case in cases:
        row = dict(case)
        row["id"] = f"{row['family']}-{row['level']}-{row['input']}"
        if row["expect"] == "cmu_or_unknown":
            row["gold"] = lexicon[row["input"]]
        rows.append(row)
    return rows


def first_failure(results: list[dict]) -> dict | None:
    failures = [row for row in results if not row["passed"]]
    if not failures:
        return None
    failures.sort(key=lambda row: (row["level"], row["family"], row["id"]))
    return failures[0]


def evaluate_symbolic(engine: Engine, cases: list[dict]) -> list[dict]:
    scored = []
    for case in cases:
        answer = engine.answer(case["task"], case["input"])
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
    return scored
