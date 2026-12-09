"""Score word-order recovery on the held-out phrases.

    python3 -m pslm.bench.order_v1            # print the table
    python3 -m pslm.bench.order_v1 --append   # also append to benchmarks/order_v1_results.jsonl

Each held-out phrase is reduced to its bag of words. A method must return the
original order. ``exact`` is the share of phrases put back exactly. ``pairs``
is the share of true neighbours (including the first and last position) that
are neighbours in the answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pslm.bench.g2p_v3 import wilson
from pslm.order.table import END, START, BigramTable, unscramble

METHODS = ("bigram_table", "alphabetical", "random_expected")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load(name: str) -> list[dict]:
    path = repo_root() / "data" / "order" / f"order_v1_{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def distinct_orders(words: list[str]) -> int:
    """Number of different sequences a bag can be arranged into."""
    total = math.factorial(len(words))
    for repeat in Counter(words).values():
        total //= math.factorial(repeat)
    return total


def pair_recall(truth: list[str], answer: list[str]) -> float:
    want = Counter(zip([START] + truth, truth + [END]))
    got = Counter(zip([START] + answer, answer + [END]))
    return sum((want & got).values()) / sum(want.values())


def score(rows: list[dict], answers: list[list[str]]) -> dict:
    def block(indices: list[int]) -> dict:
        n = len(indices)
        correct = sum(answers[i] == rows[i]["phrase"].split() for i in indices)
        pairs = sum(pair_recall(rows[i]["phrase"].split(), answers[i]) for i in indices)
        low, high = wilson(correct, n)
        return {"correct": correct, "exact": correct / n if n else None, "exact_ci95": [low, high],
                "n": n, "pairs": pairs / n if n else None}

    everything = list(range(len(rows)))
    report = block(everything)
    report["by_source"] = {
        s: block([i for i in everything if rows[i]["source"] == s]) for s in sorted({r["source"] for r in rows})
    }
    report["by_words"] = {
        str(k): block([i for i in everything if rows[i]["words"] == k]) for k in sorted({r["words"] for r in rows})
    }
    return report


def run() -> list[dict]:
    train, held = load("train"), load("heldout")
    table = BigramTable.from_phrases([row["phrase"] for row in train])
    truths = [row["phrase"].split() for row in held]
    reports = []
    bigram = score(held, [unscramble(table, words) for words in truths])
    bigram.update({"method": "bigram_table", "table_entries": table.entries(), "train_phrases": table.phrases})
    reports.append(bigram)
    alpha = score(held, [sorted(words) for words in truths])
    alpha.update({"method": "alphabetical", "table_entries": 0, "train_phrases": 0})
    reports.append(alpha)
    chance = [1.0 / distinct_orders(words) for words in truths]
    reports.append({
        "method": "random_expected", "n": len(held), "exact": sum(chance) / len(chance), "table_entries": 0,
        "train_phrases": 0, "note": "expected exact rate of a uniformly random ordering, computed, not sampled",
    })
    return reports


def render(reports: list[dict]) -> str:
    lines = ["| method | exact | 95% interval | neighbours kept | descriptions | webster | table entries |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for r in reports:
        if "by_source" not in r:
            lines.append(f"| {r['method']} | {r['exact']:.3f} |  |  |  |  | 0 |")
            continue
        low, high = r["exact_ci95"]
        lines.append(
            f"| {r['method']} | {r['exact']:.3f} | {low:.3f} to {high:.3f} | {r['pairs']:.3f} | "
            f"{r['by_source']['descriptions']['exact']:.3f} | {r['by_source']['webster']['exact']:.3f} | {r['table_entries']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)
    reports = run()
    print(render(reports))
    if args.append:
        root = repo_root()
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = "unknown"
        stamp = {
            "commit": commit,
            "heldout_sha256": hashlib.sha256((root / "data/order/order_v1_heldout.jsonl").read_bytes()).hexdigest(),
            "kind": "order_v1",
            "train_sha256": hashlib.sha256((root / "data/order/order_v1_train.jsonl").read_bytes()).hexdigest(),
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with (root / "benchmarks" / "order_v1_results.jsonl").open("a", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps({**report, **stamp}, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
