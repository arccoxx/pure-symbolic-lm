"""Unlabeled sequences from the stack, with a witness reserve that is never fit.

Provenance of a built corpus is the sha256 of each source file in
``data/stack/manifest.json`` plus the sha256 of the sequence ids. Phoneme
strings are the NRL reading of a frequency word, from ``nrl_rules.json``.
They are not CMUdict gold and they are not rows from ``data/train``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from pslm.core.morphology import Morphology
from pslm.core.phonemes import RuleSet

SEED = 0
WITNESS_COUNT = 300


@dataclass(frozen=True)
class Sample:
    sha: str
    input_sha: str
    task: str
    source: str
    symbols: tuple[str, ...]

    def payload(self) -> str:
        return json.dumps(
            {"source": self.source, "symbols": list(self.symbols), "task": self.task},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )


def sample_sha(task: str, source: str, symbols: tuple[str, ...]) -> str:
    body = json.dumps(
        {"source": source, "symbols": list(symbols), "task": task},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def input_sha(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


def make_sample(task: str, source: str, symbols: tuple[str, ...]) -> Sample:
    source_key = source.strip().lower()
    return Sample(
        sha=sample_sha(task, source_key, symbols),
        input_sha=input_sha(source_key),
        task=task,
        source=source_key,
        symbols=symbols,
    )


class WitnessView:
    """Read-only witness container. Any read during fitting is counted and refused."""

    def __init__(self, samples: tuple[Sample, ...]):
        self._samples = samples
        self.fit_accesses = 0
        self._fitting = False

    def __iter__(self):
        self._touch()
        return iter(self._samples)

    def __len__(self) -> int:
        self._touch()
        return len(self._samples)

    def __getitem__(self, index):
        self._touch()
        return self._samples[index]

    def _touch(self) -> None:
        if self._fitting:
            self.fit_accesses += 1
            raise RuntimeError("fit path accessed the witness set")

    def snapshot(self) -> tuple[Sample, ...]:
        """Evaluation read. Illegal while a fit is in progress."""
        self._touch()
        return self._samples


class Corpus:
    def __init__(self, training: tuple[Sample, ...], reserve: tuple[Sample, ...], ledger: list[dict] | None = None):
        self.training = training
        self.reserve = reserve
        self.ledger: list[dict] = list(ledger or [])
        self.witnesses = WitnessView(())
        self._fitting = False
        self._banned_inputs: set[str] = set()

    def begin_fit(self) -> None:
        self._fitting = True
        self.witnesses._fitting = True

    def end_fit(self) -> None:
        self._fitting = False
        self.witnesses._fitting = False

    def retired_shas(self) -> set[str]:
        return {row["sha"] for row in self.ledger}

    def draw_witnesses(self, rotation: int, count: int = WITNESS_COUNT, seed: int = SEED) -> tuple[Sample, ...]:
        """Draw from the never-fitted reserve, skipping every sha already in the ledger."""
        if self._fitting:
            self.witnesses.fit_accesses += 1
            raise RuntimeError("fit path accessed the witness set")
        retired = self.retired_shas()
        available = [sample for sample in self.reserve if sample.sha not in retired]
        available.sort(key=lambda sample: hashlib.sha256(f"{seed}:{rotation}:{sample.sha}".encode("utf-8")).hexdigest())
        chosen = tuple(available[:count])
        for sample in chosen:
            self.ledger.append(
                {
                    "kind": "witness",
                    "rotation": rotation,
                    "seed": seed,
                    "sha": sample.sha,
                    "source": sample.source,
                    "task": sample.task,
                }
            )
        self.witnesses = WitnessView(chosen)
        return chosen

    def training_stream(self, rotation: int | None = None) -> tuple[Sample, ...]:
        """Training rows. Ledger shas are removed even if a caller mixed the pools."""
        del rotation
        banned = self.retired_shas()
        return tuple(sample for sample in self.training if sample.sha not in banned and sample.input_sha not in self._banned_inputs)

    def bind_exclusions(self, input_shas: set[str]) -> None:
        self._banned_inputs = set(input_shas)


def exclusion_shas(rows: list[dict]) -> set[str]:
    return {input_sha(str(row["input"])) for row in rows if row.get("input")}


def split_reserve(samples: list[Sample], seed: int = SEED) -> tuple[tuple[Sample, ...], tuple[Sample, ...]]:
    """One fifth of the pool, by hash, is the witness reserve and is never fit."""
    reserve: list[Sample] = []
    training: list[Sample] = []
    for sample in samples:
        bucket = int(hashlib.sha256(f"{seed}:{sample.sha}".encode("utf-8")).hexdigest()[:2], 16)
        if bucket % 5 == 0:
            reserve.append(sample)
        else:
            training.append(sample)
    reserve.sort(key=lambda sample: sample.sha)
    training.sort(key=lambda sample: sample.sha)
    return tuple(training), tuple(reserve)


def load_excluded(root: Path) -> set[str]:
    banned: set[str] = set()
    for relative in (
        "data/heldout/heldout_v2.jsonl",
        "data/stress/stress.jsonl",
    ):
        path = root / relative
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            if row.get("input"):
                banned.add(input_sha(str(row["input"])))
    return banned


def build_samples(root: Path, banned_inputs: set[str] | None = None) -> list[Sample]:
    stack = root / "data" / "stack"
    banned = set(banned_inputs or set())
    rules = RuleSet.load(stack / "nrl_rules.json")
    homographs = _homograph_words(stack / "homographs.jsonl")
    roots = {
        line.strip().lower()
        for line in (stack / "morph_roots.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    morphology = Morphology(roots)
    samples: list[Sample] = []
    for line in (stack / "frequency_top5k.txt").read_text(encoding="utf-8").splitlines():
        word = line.strip().lower()
        if not word.isalpha():
            continue
        if input_sha(word) in banned or word in homographs:
            continue
        letters = tuple(word)
        samples.append(make_sample("letters", word, letters + ("$",)))
        pronunciation, status, _traces = rules.translate(word)
        if status == "ok" and pronunciation and pronunciation != "unknown":
            phonemes = tuple(pronunciation.split())
            samples.append(make_sample("spelling-to-sound", word, letters + ("|",) + phonemes + ("$",)))
        composed, morph_status, _morph_trace = morphology.compose(word)
        if morph_status == "ok" and "+" in composed:
            pieces = tuple(composed.split("+"))
            samples.append(make_sample("word-composition", word, letters + ("|",) + pieces + ("$",)))
    for line in (stack / "phrasebook.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        key = str(row["k"]).strip().lower()
        if input_sha(key) in banned:
            continue
        gloss = tuple(str(row["v"]).split())
        samples.append(make_sample("phrasebook", key, tuple(key.split()) + ("|",) + gloss + ("$",)))
    strings = (stack / "ontology_strings.txt").read_text(encoding="utf-8").splitlines()
    kept = 0
    for line in (stack / "ontology_edges.tsv").read_text(encoding="utf-8").splitlines():
        if kept >= 2000:
            break
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        try:
            subj = strings[int(parts[0])]
            rel = strings[int(parts[1])]
            obj = strings[int(parts[2])]
        except (ValueError, IndexError):
            continue
        query = f"{subj} {rel}"
        if input_sha(query) in banned:
            continue
        gate = int(hashlib.sha256(f"{query}\t{obj}".encode("utf-8")).hexdigest()[:2], 16)
        if gate % 40 != 0:
            continue
        samples.append(make_sample("ontology", query, (subj, rel, obj, "$")))
        kept += 1
    return samples


def _homograph_words(path: Path) -> set[str]:
    found: set[str] = set()
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        readings = [item for item in row.get("pronunciations", []) if item]
        if len(readings) >= 2 and row.get("w"):
            found.add(str(row["w"]).lower())
    return found


def corpus_sha(samples: tuple[Sample, ...]) -> str:
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(sample.sha.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def source_file_shas(root: Path) -> dict[str, str]:
    manifest = json.loads((root / "data" / "stack" / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    names = (
        "frequency_top5k.txt",
        "nrl_rules.json",
        "morph_roots.txt",
        "phrasebook.jsonl",
        "ontology_strings.txt",
        "ontology_edges.tsv",
        "homographs.jsonl",
    )
    return {name: files[name]["sha256"] for name in names}


def append_ledger(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            rows.append(json.loads(line))
    return rows
