"""Append-only readout artifact. The reservoir itself is rebuilt from the seed."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pslm.reservoir.readout import ReservoirModel
from pslm.reservoir.substrate import Reservoir, constants
from pslm.selfsup.fit import FitResult


def artifact_path() -> Path:
    return Path(__file__).resolve().parents[2].joinpath("data", "reservoir", "readout.jsonl")


def dump_record(model: ReservoirModel, *, role: str) -> dict:
    blob = model.result.canonical_bytes()
    return {
        "accepted": model.result.accepted,
        "choices": [[task, code, symbol, nxt] for (task, code, symbol), nxt in model.result.choices],
        "constants": constants(),
        "halt": model.result.halt,
        "hyperparameters": model.reservoir.hyperparameters(),
        "learned_parameters": model.learned_parameters(),
        "probe_matched": model.result.probe_matched,
        "readout_sha256": hashlib.sha256(blob).hexdigest(),
        "reservoir_sha256": model.reservoir.sha256(),
        "reservoir_units": model.reservoir_units(),
        "role": role,
        "train_residual_per_epoch": list(model.result.train_residual_per_epoch),
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def model_from_record(record: dict) -> ReservoirModel:
    if record.get("constants") != constants():
        raise RuntimeError("reservoir constants do not match this build")
    reservoir = Reservoir.from_spec(record["hyperparameters"])
    if reservoir.sha256() != record["reservoir_sha256"]:
        raise RuntimeError("rebuilt reservoir sha256 does not match the artifact")
    choices = tuple(((row[0], row[1], row[2]), row[3]) for row in record["choices"])
    result = FitResult(
        choices=choices,
        audit=(),
        train_residual_per_epoch=tuple(record.get("train_residual_per_epoch") or ()),
        snapshots=(),
        accepted=int(record.get("accepted") or 0),
        halt=str(record.get("halt") or ""),
        probe_matched=bool(record.get("probe_matched")),
        learned_float_parameters=0,
    )
    digest = hashlib.sha256(result.canonical_bytes()).hexdigest()
    if digest != record["readout_sha256"]:
        raise RuntimeError("readout sha256 does not match the artifact")
    return ReservoirModel(reservoir, result)


def latest_headline(path: Path | None = None) -> ReservoirModel | None:
    src = Path(path) if path is not None else artifact_path()
    if not src.exists():
        return None
    last = None
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        record = json.loads(line)
        if record.get("role") == "headline":
            last = record
    if last is None:
        return None
    return model_from_record(last)
