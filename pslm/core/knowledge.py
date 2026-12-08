"""Append-only knowledge log. A later record with the same key supersedes earlier ones.

Lines are never deleted or rewritten. Lookup walks the file from the start and
keeps the last record for each key.
"""

from __future__ import annotations

import json
from pathlib import Path


class AppendLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def append(self, record: dict) -> None:
        if "k" not in record:
            raise ValueError("record needs k")
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        if "\n" in line:
            raise ValueError("record must be one line")
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def records(self) -> list[dict]:
        rows = []
        text = self.path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if line:
                rows.append(json.loads(line))
        return rows

    def materialize(self) -> dict[str, dict]:
        current: dict[str, dict] = {}
        for row in self.records():
            current[str(row["k"])] = row
        return current
