"""Time-neuron substrate.

Waves are synthesized from the symbolic trace. Peaks in that wave are the
neurons, discovered after the wave exists. This follows the timemachines idea
of building a temporal field and reading it out, not a step-by-step state
machine.

arccoxx/timemachines is a large research tree without a small stable neuron
API this project can import. The local implementation is used unless that
package is installed and exposes `TemporalLogicProcessor`. The package is
never required.
"""

from __future__ import annotations

import math

from pslm.hal.backend import Backend, matmul


class TimeNeurons:
    name = "time_neurons"
    learned = True

    def __init__(self, backend: Backend):
        self.backend = backend
        self.frequencies = (1.0, 2.0, 3.0, 5.0)
        self.decays = (0.15, 0.2, 0.25, 0.3)
        self.readout = [[0.25, 0.25, 0.25, 0.25]]
        self._upstream = _optional_upstream()

    def parameter_count(self) -> int:
        return len(self.frequencies) + len(self.decays) + 4

    def run(self, core: dict) -> dict:
        spikes = _spikes(core)
        wave = _synthesize(spikes, self.frequencies, self.decays)
        peaks = _peaks(wave)
        features = [[peaks.get("count", 0.0), peaks.get("max", 0.0), peaks.get("energy", 0.0), peaks.get("first", 0.0)]]
        score = matmul(features, _transpose(self.readout), self.backend)
        return {
            "learned_parameters": self.parameter_count(),
            "output": core["output"],
            "peaks": peaks,
            "score": score[0][0],
            "steps": len(wave),
            "substrate": self.name,
            "upstream": self._upstream,
        }


def _spikes(core: dict) -> list[int]:
    times = []
    for index, item in enumerate(core.get("trace") or []):
        token = f"{item.get('layer')}:{item.get('id')}"
        if sum(ord(ch) for ch in token) % 3 == 0:
            times.append(index + 1)
    return times or [1]


def _synthesize(spikes: list[int], frequencies, decays) -> list[float]:
    length = 32
    wave = []
    for t in range(length):
        value = 0.0
        for spike in spikes:
            lag = t - (spike % length)
            if lag < 0:
                continue
            for freq, decay in zip(frequencies, decays):
                value += math.exp(-decay * lag) * math.sin(freq * lag)
        wave.append(value)
    return wave


def _peaks(wave: list[float]) -> dict:
    found = []
    energy = 0.0
    maximum = 0.0
    for index, value in enumerate(wave):
        energy += value * value
        maximum = max(maximum, abs(value))
        if 0 < index < len(wave) - 1 and wave[index - 1] < value >= wave[index + 1]:
            found.append(index)
    return {
        "count": float(len(found)),
        "energy": energy,
        "first": float(found[0] if found else -1),
        "max": maximum,
    }


def _transpose(rows):
    return [list(col) for col in zip(*rows)]


def _optional_upstream() -> str:
    try:
        import timemachines  # type: ignore
    except Exception:
        return "local-minimal"
    if hasattr(timemachines, "TemporalLogicProcessor"):
        return "timemachines.TemporalLogicProcessor"
    return "timemachines-present-but-unused"
