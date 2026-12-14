"""Train the decoder, tune one threshold on a dev set, then score all three outputs on a frozen test set."""
import json, math, sys, time
import numpy as np, torch
sys.path.insert(0, "../voice-count")
import spectral_decoder as sd
import count_voices as cv

torch.set_num_threads(2)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

net = sd.ColourNet()
log("training")
val = sd.train(net, log=log)
log(f"held-out single-voice error {val:.4f}")
torch.save(net.state_dict(), "colour_net.pt")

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
    return voices, parts, sum(parts) + sd.NOISE * rng.standard_normal(n)

def run_set(seed, per_kind):
    rng = np.random.default_rng(seed); items = []
    for kind in ("1", "2", "3", "octave"):
        for _ in range(per_kind):
            voices, parts, audio = make_mixture(rng, kind)
            start = sd.RATE // 2
            sols = sd.decode(net, sd.spectrum(audio, start))
            base = cv.analyse(audio, sd.RATE)
            items.append({"kind": kind, "true_f0": sorted(v["f0"] for v in voices), "solutions": sols,
                          "baseline_count": int(base["most_at_once_sustained"]),
                          "parts": [sd.spectrum(p, start) for p in parts], "mix": sd.spectrum(audio, start),
                          "audio": audio, "voices": voices})
    return items

def score(items, ratio):
    rows = {}
    for kind in ("1", "2", "3", "octave"):
        sub = [it for it in items if it["kind"] == kind]
        right = hits = total = base_right = 0
        for it in sub:
            pick = sd.choose(it["solutions"], ratio)
            right += len(pick["f0"]) == len(it["true_f0"])
            base_right += it["baseline_count"] == len(it["true_f0"])
            for t in it["true_f0"]:
                total += 1
                hits += any(abs(1200 * math.log2(f / t)) <= 50 for f in pick["f0"])
        rows[kind] = {"n": len(sub), "count_right": right, "pitches_found": hits, "pitches_total": total,
                      "baseline_count_right": base_right}
    return rows

log("dev set"); dev = run_set(101, 15)
grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
dev_scores = {r: sum(v["count_right"] for v in score(dev, r).values()) for r in grid}
ratio = max(grid, key=lambda r: dev_scores[r])
log("dev count-right by ratio", dev_scores, "chosen", ratio)

log("test set"); test = run_set(202, 30)
results = {"held_out_single_voice_error": val, "ratio_grid_dev": dev_scores, "ratio": ratio,
           "ratio_on_grid_edge": ratio in (grid[0], grid[-1]), "pitch_and_count": score(test, ratio)}
log(json.dumps(results["pitch_and_count"]))

# sound output: how close is each decoded voice's spectrum to that voice recorded alone?
def lsd(a, b): return float(np.sqrt(np.mean((20 * np.log10((a + sd.EPS) / (b + sd.EPS))) ** 2)))
dec, naive = [], []
example = None
for it in test:
    if it["kind"] != "2": continue
    pick = sd.choose(it["solutions"], ratio)
    if len(pick["f0"]) != 2 or any(abs(1200 * math.log2(f / t)) > 50 for f, t in zip(pick["f0"], it["true_f0"])): continue
    spectra = sd.voice_spectra(net, pick)
    order = np.argsort([v["f0"] for v in it["voices"]])
    for j, vi in enumerate(order):
        dec.append(lsd(spectra[j], it["parts"][vi])); naive.append(lsd(it["mix"], it["parts"][vi]))
    example = example or (it, pick)
results["sound"] = {"pairs_scored": len(dec) // 2, "decoded_voice_error_db_median": float(np.median(dec)),
                    "undivided_mixture_error_db_median": float(np.median(naive))}
log(json.dumps(results["sound"]))
if example:
    from scipy.io import wavfile
    it, pick = example; rng = np.random.default_rng(1); n = len(it["audio"])
    outs = [it["audio"]] + [sd.resynthesise(net, f, c, g, n, rng) for f, c, g in zip(pick["f0"], pick["code"], pick["log_gain"])]
    peak = max(np.abs(o).max() for o in outs)
    for name, o in zip(("example_mixture", "example_voice_low", "example_voice_high"), outs):
        wavfile.write(name + ".wav", sd.RATE, (o / peak * 30000).astype(np.int16))

# scheme output: grid test on decoded pitch tracks of single voices
def contour(rng, kind, retune, seconds=8.0):
    n = int(seconds * 1000); c = np.zeros(n); on = np.ones(n, bool); i = 0
    if kind == "speech":
        while i < n:
            d = int(rng.uniform(150, 350)); a = -1900 + rng.uniform(-400, 400); s = rng.uniform(-300, 300)
            c[i:i + d] = a + s * np.arange(min(d, n - i)) / d; i += d
            gap = int(rng.uniform(50, 130)); on[i:i + gap] = False; c[i:i + gap] = a + s; i += gap
    else:
        semi = -17; target = np.zeros(n)
        while i < n:
            semi += rng.choice([-1, 1]) * int(rng.integers(1, 5)); semi = min(max(semi, -24), -10)
            off = rng.uniform(-50, 50) if kind == "free" else 12 * rng.standard_normal()
            d = int(rng.uniform(600, 1200)); target[i:i + d] = 100 * semi + off; i += d
        y = target[0]; k = 1 - math.exp(-1 / 30); z = 0; kd = 1 - math.exp(-2 * math.pi * 2 / 1000); drift = np.zeros(n)
        for j in range(n):
            y += k * (target[j] - y); c[j] = y; z += kd * (rng.standard_normal() - z); drift[j] = z
        c += drift * 6 / drift.std() + 2 * rng.standard_normal(n)
    if retune is not None:
        k = 1 - math.exp(-1 / retune) if retune > 0 else 1; out = c[0]
        for j in range(n):
            out += k * (100 * round(c[j] / 100) - out); c[j] = out
    return c, on

def single_voice_track(frames, cands=3, steps=60, chunk=150):
    """Decode many one-voice frames at once: the pitch of each (same search as sd.decode, batched)."""
    out = []
    for lo in range(0, len(frames), chunk):
        block = frames[lo:lo + chunk]; F = len(block)
        starts = [(sd.salience_peaks(fr, cands) * cands)[:cands] for fr in block]
        obs = torch.tensor(np.repeat(block, cands, axis=0), dtype=torch.float32)
        p = torch.log(torch.tensor(starts, dtype=torch.float32).reshape(-1, 1)).requires_grad_(True)
        u = torch.zeros(F * cands, 1, 3, requires_grad=True)
        g = torch.zeros(F * cands, 1, requires_grad=True)
        opt = torch.optim.Adam([{"params": [p], "lr": 0.003}, {"params": [u], "lr": 0.1}, {"params": [g], "lr": 0.1}])
        for _ in range(steps):
            loss = sd.spectral_loss(sd.mix(sd.decode_voices(net, p.exp(), torch.tanh(u), g)), obs)
            opt.zero_grad(); loss.sum().backward(); opt.step()
        with torch.no_grad():
            loss = sd.spectral_loss(sd.mix(sd.decode_voices(net, p.exp(), torch.tanh(u), g)), obs).reshape(F, cands)
            best = loss.argmin(1)
            out += p.exp().reshape(F, cands)[torch.arange(F), best].tolist()
    return out

def scheme_run(seed):
    rng = np.random.default_rng(seed); table = {}
    for kind in ("speech", "free", "straight"):
        for retune in (None, 0, 30):
            found = tested = 0; errs = []
            for _ in range(3):
                c, on = contour(rng, kind, retune)
                hz = np.repeat(np.where(on, 440 * 2 ** (c / 1200), 0), sd.RATE // 1000)
                v = sd.random_voice(rng)
                audio = sd.synth(v, len(hz), rng, f0_track=hz) + sd.NOISE * rng.standard_normal(len(hz))
                top = np.abs(audio).max()
                starts = list(range(0, len(audio) - sd.N_FFT, 256))
                loud = [np.sqrt(np.mean(audio[a:a + sd.N_FFT] ** 2)) >= 0.1 * top / 3 for a in starts]
                got = single_voice_track(np.stack([sd.spectrum(audio, a) for a, ok in zip(starts, loud) if ok]))
                cents, it_got = [], iter(got)
                for a, ok in zip(starts, loud):
                    if not ok: cents.append(None); continue
                    value = 1200 * math.log2(next(it_got) / 440); cents.append(value)
                    mid = (a + sd.N_FFT // 2) // 16
                    if on[mid]: errs.append(value - c[mid])
                g = sd.grid_spectrum(cents)
                if g["status"] == "ok": tested += 1; found += bool(g["found"])
            table[f"{kind}/{'natural' if retune is None else 'retune_%dms' % retune}"] = {
                "grid_found": found, "tested": tested, "pitch_error_cents_median_abs": float(np.median(np.abs(errs)))}
            log(kind, retune, table[f"{kind}/{'natural' if retune is None else 'retune_%dms' % retune}"])
    return table

log("scheme output")
results["scheme"] = scheme_run(303)
json.dump(results, open("results.json", "w"), indent=1)
log("done")
