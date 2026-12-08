#!/usr/bin/env python3
"""One local command: build the stack if needed, test, append a benchmark run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> int:
    manifest = ROOT / "data" / "stack" / "manifest.json"
    if not manifest.exists():
        run([sys.executable, "scripts/build_pruned_stack.py"])
    if not (ROOT / "data" / "heldout" / "heldout.sha256").exists():
        run([sys.executable, "scripts/build_heldout.py"])
    run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
    run([sys.executable, "scripts/bench_platform.sh"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
