#!/usr/bin/env python3
"""Download every remote reference source, check its sha256, and normalise it.

    python3 scripts/fetch_refs.py                    # all remote sources
    python3 scripts/fetch_refs.py moby oewn2024      # some
    python3 scripts/fetch_refs.py --raw-dir DIR      # read DIR/<name>.raw; no network

Output goes to data/refs/cache/norm/, which is not in git.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pslm.refs.registry import fetch, load_registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--raw-dir", default=None)
    args = parser.parse_args()
    for source in load_registry():
        if source.is_local or (args.names and source.name not in args.names):
            continue
        raw_from = Path(args.raw_dir) / f"{source.name}.raw" if args.raw_dir else None
        counts = fetch(source, raw_from=raw_from)
        print(json.dumps({"name": source.name, "rows": counts}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
