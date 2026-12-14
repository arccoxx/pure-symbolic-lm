"""Write the dev and test mixtures of experiment.py as raw audio, so the page's JavaScript decoders can be scored on them."""
import json, math, sys
import numpy as np
import spectral_decoder as sd

def make_mixture(rng, kind):
    while True:
        if kind == "octave":
            a = sd.random_voice(rng, 90, 200); b = sd.random_voice(rng)
            b["f0"] = 2 * a["f0"] * 2 ** (rng.uniform(-10, 10) / 1200); voices = [a, b]
        else:
            voices = [sd.random_voice(rng) for _ in range(int(kind))]
        f = sorted(v["f0"] for v in voices)
        if all(1200 * math.log2(y / x) >= 150 for x, y in zip(f, f[1:])) or kind == "octave":
            break
    n = int(1.5 * sd.RATE)
    parts = [sd.synth(v, n, rng) for v in voices]
    return voices, sum(parts) + sd.NOISE * rng.standard_normal(n)

out = sys.argv[1]
for name, seed, per in (("dev", 101, 15), ("test", 202, 30)):
    rng = np.random.default_rng(seed); truth = []; audio = []
    for kind in ("1", "2", "3", "octave"):
        for _ in range(per):
            voices, x = make_mixture(rng, kind)
            truth.append({"kind": kind, "f0": sorted(v["f0"] for v in voices)}); audio.append(x.astype(np.float32))
    np.concatenate(audio).tofile(f"{out}/{name}.f32")
    json.dump({"rate": sd.RATE, "samples_each": len(audio[0]), "items": truth}, open(f"{out}/{name}.json", "w"))
