"""Symbolic engine. Same input yields the same canonical result. No neural imports."""

from __future__ import annotations

import json
from pathlib import Path

from pslm.core.encyclopedia import Encyclopedia
from pslm.core.knowledge import AppendLog
from pslm.core.letters import graphemes
from pslm.core.morphology import Morphology
from pslm.core.ontology import Ontology
from pslm.core.phonemes import RuleSet
from pslm.core.phrasebook import Phrasebook
from pslm.core.trace import result, step

TASKS = (
    "spelling-to-sound",
    "word-composition",
    "phrasebook",
    "ontology",
    "define",
    "describe",
)


def _load_homographs(path: Path) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    if not path.exists():
        return table
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        readings = [item for item in row.get("pronunciations", []) if item]
        if len(readings) >= 2:
            table[str(row["w"]).lower()] = readings
    return table


def stack_dir() -> Path:
    # A checkout keeps the stack in data/stack. An installed wheel carries the same files as
    # pslm/_stack (see pyproject.toml), so `pip install` gives a working engine.
    checkout = Path(__file__).resolve().parents[2] / "data" / "stack"
    if checkout.is_dir():
        return checkout
    return Path(__file__).resolve().parents[1] / "_stack"


def stack_bytes(path: Path | None = None) -> int:
    root = path or stack_dir()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return int(manifest["stack_bytes"])


class Engine:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else stack_dir()
        self.rules = RuleSet.load(self.root / "nrl_rules.json")
        self.homographs = _load_homographs(self.root / "homographs.jsonl")
        roots = {
            line.strip()
            for line in (self.root / "morph_roots.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        self.morphology = Morphology(roots)
        phrases = {}
        glosses = {}
        descriptions = {}
        for line in (self.root / "phrasebook.jsonl").read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                phrases[row["k"]] = row["v"]
        for line in (self.root / "webster_top5k.jsonl").read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                glosses[row["w"]] = row["g"]
        for line in (self.root / "descriptions_top5k.jsonl").read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                descriptions[row["w"]] = row["d"]
        corrections = AppendLog(self.root / "corrections.jsonl")
        correction_rows = corrections.records()
        for row in correction_rows:
            kind = row.get("kind")
            if kind == "phrase":
                phrases[row["k"]] = row["v"]
            elif kind == "define":
                glosses[row["k"]] = row["v"]
            elif kind == "describe":
                descriptions[row["k"]] = row["v"]
        self.phrasebook = Phrasebook(phrases)
        self.encyclopedia = Encyclopedia(glosses, descriptions)
        strings = [
            line
            for line in (self.root / "ontology_strings.txt").read_text(encoding="utf-8").splitlines()
        ]
        edges = []
        for line in (self.root / "ontology_edges.tsv").read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            a, b, c = line.split("\t")
            edges.append((int(a), int(b), int(c)))
        self.ontology = Ontology(strings, edges)
        self.ontology.apply_records(correction_rows)
        self.symbolic_count = self._count(roots, phrases, glosses, descriptions, edges)

    def _count(self, roots, phrases, glosses, descriptions, edges) -> dict:
        return {
            "rules": len(self.rules.rules),
            "morph_roots": len(roots),
            "phrases": len(phrases),
            "definitions": len(glosses),
            "descriptions": len(descriptions),
            "edges": len(edges),
            "learned_parameters": 0,
            "stack_bytes": stack_bytes(self.root),
        }

    def answer(self, task: str, text: str) -> dict:
        letters = graphemes(text)
        candidates: list[str] = []
        if task == "spelling-to-sound":
            ambiguous = self.homographs.get(text.strip().lower())
            if ambiguous and len(ambiguous) >= 2:
                output, status = "unknown", "unknown"
                traces = [
                    step("phoneme", f"ambig:{index}", pronunciation)
                    for index, pronunciation in enumerate(ambiguous)
                ]
                candidates = list(ambiguous)
            else:
                output, status, traces = self.rules.translate(text)
                candidates = self.rules.candidates(text)
        elif task == "word-composition":
            output, status, traces = self.morphology.compose(text)
        elif task == "phrasebook":
            output, status, traces = self.phrasebook.lookup(text)
        elif task == "ontology":
            output, status, traces = self.ontology.traverse(text)
        elif task == "define":
            output, status, traces = self.encyclopedia.define(text)
        elif task == "describe":
            output, status, traces = self.encyclopedia.describe(text)
        else:
            output, status = "unknown", "unknown"
            traces = [step("engine", "task:unknown", task)]
        if not candidates:
            candidates = [output] if status == "ok" else []
        # Abstention is itself a candidate the router is allowed to keep.
        if output == "unknown" and "unknown" not in candidates:
            candidates.append("unknown")
        payload = result(task, text, output, status, letters + traces)
        payload["candidates"] = candidates
        return payload
