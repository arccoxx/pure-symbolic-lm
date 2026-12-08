"""Train only the readout. The substrate bytes are checked before and after.

Contexts are ``(task, reservoir code, current symbol)``. The code is a fixed
random projection of the state, part of the frozen substrate. The accepted map
from that context to the next symbol is the readout. Candidates and the
acceptance test are :func:`pslm.selfsup.fit.fit_stream`: a change is kept only
when the non-negative residual, the count of next-symbol misses, strictly falls.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pslm.reservoir.combine import combine_answer
from pslm.reservoir.substrate import Reservoir, ReservoirSpec
from pslm.selfsup.fit import FitResult, fit_stream, unambiguous_probe
from pslm.selfsup.predict import Table


def drive_positions(reservoir: Reservoir, task: str, symbols: tuple[str, ...]) -> list[tuple[tuple[str, str, str], str]]:
    state = reservoir.zeros()
    found = []
    for index in range(len(symbols) - 1):
        state = reservoir.step(state, symbols[index])
        found.append(((task, reservoir.code(state), symbols[index]), symbols[index + 1]))
    return found


def _spec_from_dict(data: dict) -> ReservoirSpec:
    return ReservoirSpec(
        size=int(data["size"]),
        density_millis=int(data["density_millis"]),
        seed=int(data["seed"]),
        leak_num=int(data["leak_num"]),
        leak_den=int(data["leak_den"]),
        gain_shift=int(data["gain_shift"]),
        code_bits=int(data["code_bits"]),
        clip=int(data["clip"]),
        input_gain=int(data["input_gain"]),
    )


@dataclass
class ReadoutModel:
    reservoir: Reservoir
    result: FitResult

    def learned_parameters(self) -> int:
        return len(self.result.choices)

    def readout_bytes(self) -> bytes:
        return self.result.canonical_bytes()

    def readout_sha256(self) -> str:
        return hashlib.sha256(self.readout_bytes()).hexdigest()

    def answer(self, engine, task: str, text: str) -> dict:
        symbolic = engine.answer(task, text)
        homograph = False
        generated = "unknown"
        if task == "spelling-to-sound":
            readings = engine.homographs.get(text.strip().lower())
            homograph = bool(readings and len(readings) >= 2)
            if not homograph:
                generated = self.generate(task, text)
        combined = combine_answer(symbolic, task, text, generated, homograph)
        combined["core"] = symbolic
        combined["reservoir"] = {
            "enabled": True,
            "learned_float_parameters": 0,
            "learned_parameters": self.learned_parameters(),
            "loaded": True,
            "readout_sha256": self.readout_sha256(),
            "reservoir_sha256": self.reservoir.sha256(),
            "reservoir_units": self.reservoir.spec.size,
        }
        return combined

    def generate(self, task: str, text: str) -> str:
        raw = text.strip().lower()
        if task == "ontology":
            parts = raw.split()
            if len(parts) != 2:
                return "unknown"
            state = self.reservoir.zeros()
            state = self.reservoir.step(state, parts[0])
            state = self.reservoir.step(state, parts[1])
            nxt = Table(self.result).predict((task, self.reservoir.code(state), parts[1]))
            if nxt is None or nxt == "$":
                return "unknown"
            return nxt
        if task == "spelling-to-sound":
            prefix = tuple(raw)
            limit = 16
            joiner = " "
        elif task == "word-composition":
            prefix = tuple(raw)
            limit = 8
            joiner = "+"
        elif task == "phrasebook":
            prefix = tuple(raw.split())
            limit = 24
            joiner = " "
        else:
            return "unknown"
        symbols = list(prefix)
        symbols.append("|")
        state = self.reservoir.zeros()
        for symbol in symbols:
            state = self.reservoir.step(state, symbol)
        table = Table(self.result)
        emitted: list[str] = []
        for _ in range(limit):
            nxt = table.predict((task, self.reservoir.code(state), symbols[-1]))
            if nxt is None or nxt == "$" or nxt == "|":
                break
            emitted.append(nxt)
            symbols.append(nxt)
            state = self.reservoir.step(state, nxt)
        if not emitted:
            return "unknown"
        return joiner.join(emitted)

    def to_record(self) -> dict:
        return {
            "choices": [[task, code, symbol, nxt] for (task, code, symbol), nxt in self.result.choices],
            "halt": self.result.halt,
            "hyperparameters": self.reservoir.spec.as_dict(),
            "learned_float_parameters": 0,
            "learned_parameters": self.learned_parameters(),
            "readout_sha256": self.readout_sha256(),
            "reservoir_sha256": self.reservoir.sha256(),
            "reservoir_units": self.reservoir.spec.size,
        }

    @classmethod
    def from_record(cls, record: dict) -> ReadoutModel:
        spec = _spec_from_dict(record["hyperparameters"])
        reservoir = Reservoir.generate(spec)
        if reservoir.sha256() != record["reservoir_sha256"]:
            raise ValueError("reservoir sha256 does not match the record")
        choices = tuple(
            ((str(row[0]), str(row[1]), str(row[2])), str(row[3])) for row in record["choices"]
        )
        result = FitResult(
            choices=choices,
            audit=(),
            train_residual_per_epoch=(),
            snapshots=(),
            accepted=len(choices),
            halt=str(record.get("halt") or ""),
            probe_matched=False,
            learned_float_parameters=0,
        )
        model = cls(reservoir, result)
        if model.readout_sha256() != record["readout_sha256"]:
            raise ValueError("readout sha256 does not match the record")
        return model


def fit_readout(corpus, reservoir: Reservoir, *, budget: int = 1000000, max_epochs: int = 4) -> ReadoutModel:
    """Fit the readout on ``corpus.training_stream()`` only.

    The witness container is armed for the duration. A read raises.
    Reservoir bytes are compared before and after and must be identical.
    """
    before = reservoir.substrate_bytes()
    corpus.begin_fit()
    try:
        positions = []
        for sample in corpus.training_stream():
            positions.extend(drive_positions(reservoir, sample.task, sample.symbols))
        probe = unambiguous_probe(positions)
        result = fit_stream(positions, probe, budget=budget, max_epochs=max_epochs)
    finally:
        corpus.end_fit()
    after = reservoir.substrate_bytes()
    if after != before:
        raise RuntimeError("reservoir substrate changed during readout fitting")
    return ReadoutModel(reservoir, result)


def append_record(path, record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
