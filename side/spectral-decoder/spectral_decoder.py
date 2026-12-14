"""A trained spectral decoder.

The decoder maps a small code for one voice (pitch, loudness, three numbers for
the voice's colour) to that voice's magnitude spectrum. The part that is
trained is the colour: a small network learns, from spectra of single voices,
how loud each overtone should be. A mixture is the sum of several decoded
voices. "Decoding" a spectrum means searching for the number of voices and the
codes whose decoded sum reproduces it.

Three outputs come from the decoded codes:
  pitches  - one per voice found
  sound    - each voice re-synthesised alone from its code
  scheme   - a grid test on the decoded pitch track (see grid_spectrum)

Everything here is tested on synthetic voices only.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

RATE = 16000
N_FFT = 1024
DF = RATE / N_FFT
TOP_HZ = 4000.0
BINS = int(TOP_HZ / DF) + 1
F0_LOW, F0_HIGH = 90.0, 400.0
OVERTONES = int(TOP_HZ / F0_LOW)
EPS = 3e-3
NOISE = 0.003
CODE_RANGES = ((300.0, 900.0), (1000.0, 2500.0), (0.8, 1.6))   # two resonances, tilt

FREQS = torch.arange(BINS, dtype=torch.float32) * DF
WINDOW = np.hanning(N_FFT + 1)[:-1]


# ---- the synthetic world --------------------------------------------------------
def true_envelope(hz, resonance1, resonance2, tilt):
    """Loudness of an overtone at frequency hz for a voice with this colour."""
    hz = np.maximum(hz, 50.0)
    return (hz / 100.0) ** (-tilt) * (1 + 2 * np.exp(-((hz - resonance1) / 250) ** 2)
                                      + 1.5 * np.exp(-((hz - resonance2) / 350) ** 2))


def random_voice(rng, low=F0_LOW, high=F0_HIGH):
    return {"f0": float(np.exp(rng.uniform(np.log(low), np.log(high)))),
            "colour": [float(rng.uniform(a, b)) for a, b in CODE_RANGES],
            "gain": float(np.exp(rng.uniform(np.log(0.5), np.log(1.0))))}


def synth(voice, samples, rng, f0_track=None):
    """Audio for one voice. f0_track (Hz per sample, 0 = silent) overrides voice['f0']."""
    f0 = np.full(samples, voice["f0"]) if f0_track is None else np.asarray(f0_track, float)
    on = f0 > 0
    f0 = np.where(on, f0, 100.0)
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    out = np.zeros(samples)
    for h in range(1, int(TOP_HZ / f0.min()) + 1):
        hz = h * f0
        amp = np.where(hz < TOP_HZ, true_envelope(hz, *voice["colour"]), 0.0)
        out += amp * np.sin(h * phase + rng.uniform(0, 2 * np.pi))
    if f0_track is not None:                       # soften note starts and stops
        gate = np.convolve(on.astype(float), np.ones(160) / 160, mode="same")
        out *= gate
    return voice["gain"] * out


def spectrum(audio, start=0):
    """Magnitude spectrum of one 64 ms slice, scaled so a sine of amplitude A peaks at A."""
    frame = audio[start:start + N_FFT] * WINDOW
    return np.abs(np.fft.rfft(frame))[:BINS] / (N_FFT / 4)


def normalise_colour(colour):
    return [2 * (v - a) / (b - a) - 1 for v, (a, b) in zip(colour, CODE_RANGES)]


# ---- the decoder ----------------------------------------------------------------
class ColourNet(nn.Module):
    """Trained part: (colour code, frequency) -> log loudness of an overtone there."""

    def __init__(self, width=64, waves=8):
        super().__init__()
        self.waves = waves
        self.net = nn.Sequential(nn.Linear(3 + 1 + 2 * waves, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, code, hz):
        x = hz / TOP_HZ
        m = torch.arange(1, self.waves + 1, dtype=torch.float32)
        feats = [x.unsqueeze(-1), torch.sin(math.pi * x.unsqueeze(-1) * m), torch.cos(math.pi * x.unsqueeze(-1) * m)]
        return self.net(torch.cat([code] + feats, dim=-1)).squeeze(-1)


def lobe(x):
    """Shape of one overtone in the spectrum (Hann window), x in bins from its centre."""
    return (torch.sinc(x) + 0.5 * torch.sinc(x - 1) + 0.5 * torch.sinc(x + 1)).abs()


def decode_voices(net, f0, code, log_gain):
    """Codes -> spectra. f0, log_gain: [B, V]; code: [B, V, 3]. Returns [B, V, BINS]."""
    h = torch.arange(1, OVERTONES + 1, dtype=torch.float32)
    hz = f0.unsqueeze(-1) * h                                              # [B, V, H]
    loud = net(code.unsqueeze(-2).expand(*hz.shape, 3), hz) + log_gain.unsqueeze(-1)
    amp = torch.exp(loud) * (hz < TOP_HZ)
    offset = (FREQS - hz.unsqueeze(-1)) / DF                               # [B, V, H, BINS]
    return (amp.unsqueeze(-1) * lobe(offset)).sum(-2)


def mix(voice_spectra):
    """Voices add as powers, since their phases are unrelated."""
    return torch.sqrt((voice_spectra ** 2).sum(1) + 1e-8)


def spectral_loss(predicted, observed):
    return ((torch.log(predicted + EPS) - torch.log(observed + EPS)) ** 2).mean(-1)


def train(net, frames=6000, steps=2500, seed=0, log=print):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    voices = [random_voice(rng) for _ in range(frames)]
    obs = np.stack([spectrum(synth(v, N_FFT, rng) + NOISE * rng.standard_normal(N_FFT)) for v in voices])
    obs = torch.tensor(obs, dtype=torch.float32)
    f0 = torch.tensor([[v["f0"]] for v in voices], dtype=torch.float32)
    code = torch.tensor([[normalise_colour(v["colour"])] for v in voices], dtype=torch.float32)
    gain = torch.log(torch.tensor([[v["gain"]] for v in voices], dtype=torch.float32))
    held = slice(frames - 500, frames)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        idx = torch.randint(0, frames - 500, (64,))
        loss = spectral_loss(mix(decode_voices(net, f0[idx], code[idx], gain[idx])), obs[idx]).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log and step % 500 == 0:
            log(f"  step {step}: training error {loss.item():.4f}")
    with torch.no_grad():
        val = spectral_loss(mix(decode_voices(net, f0[held], code[held], gain[held])), obs[held]).mean().item()
    return val


# ---- decoding: search for the codes that reproduce a spectrum --------------------
def salience_peaks(residual, count=8):
    """Likely pitches in a spectrum: where the first 8 overtones line up."""
    grid = F0_LOW * 2 ** (np.arange(0, 1200 * math.log2(F0_HIGH / F0_LOW), 20) / 1200)
    bins = np.arange(BINS) * DF
    score = np.zeros(len(grid))
    for h in range(1, 9):
        score += np.interp(h * grid, bins, residual, right=0.0) / math.sqrt(h)
    peaks = [i for i in range(1, len(grid) - 1) if score[i] >= score[i - 1] and score[i] > score[i + 1]]
    peaks.sort(key=lambda i: -score[i])
    return [float(grid[i]) for i in peaks[:count]] or [float(grid[int(score.argmax())])]


def decode(net, observed, max_voices=3, steps=100, candidates=8):
    """Returns one solution per voice count 1..max_voices:
    [{'error', 'f0': [...], 'code': [...], 'log_gain': [...]}, ...]."""
    obs = torch.tensor(observed, dtype=torch.float32)
    solutions, current = [], None
    for k in range(max_voices):
        if current is None:
            residual = observed
        else:
            with torch.no_grad():
                fitted = mix(decode_voices(net, current["p"].exp()[None], torch.tanh(current["u"])[None], current["g"][None]))[0]
            residual = np.sqrt(np.clip(observed ** 2 - fitted.numpy() ** 2, 0, None))
        cands = salience_peaks(residual, candidates)
        C = len(cands)
        p_new = torch.log(torch.tensor(cands, dtype=torch.float32)).unsqueeze(1)
        u_new = torch.zeros(C, 1, 3)
        with torch.no_grad():                                   # starting loudness from the residual
            h = torch.arange(1, 6, dtype=torch.float32)
            hz = p_new.exp() * h
            seen = torch.tensor(np.stack([np.interp(row, np.arange(BINS) * DF, residual) for row in hz.numpy()]),
                                dtype=torch.float32)
            base = net(torch.zeros(C, 5, 3), hz)
            g_new = (torch.log(seen + 1e-3) - base).mean(1, keepdim=True)
        if current is None:
            p, u, g = p_new, u_new, g_new
        else:
            p = torch.cat([current["p"].expand(C, -1), p_new], 1)
            u = torch.cat([current["u"].expand(C, -1, -1), u_new], 1)
            g = torch.cat([current["g"].expand(C, -1), g_new], 1)
        p, u, g = (t.clone().requires_grad_(True) for t in (p, u, g))
        opt = torch.optim.Adam([{"params": [p], "lr": 0.003}, {"params": [u], "lr": 0.1}, {"params": [g], "lr": 0.05}])
        for _ in range(steps):
            loss = spectral_loss(mix(decode_voices(net, p.exp(), torch.tanh(u), g)), obs)
            opt.zero_grad(); loss.sum().backward(); opt.step()
        with torch.no_grad():
            loss = spectral_loss(mix(decode_voices(net, p.exp(), torch.tanh(u), g)), obs)
            f = p.exp()
            bad = (f < 0.9 * F0_LOW) | (f > 1.1 * F0_HIGH)
            cents = 1200 * torch.log2(f.unsqueeze(2) / f.unsqueeze(1)).abs() + 1e6 * torch.eye(f.shape[1])
            invalid = bad.any(1) | (cents.amin((1, 2)) < 40)    # outside the range, or two voices on one pitch
            loss = torch.where(invalid, torch.full_like(loss, float("inf")), loss)
            best = int(loss.argmin())
        if not math.isfinite(loss[best].item()):
            break
        current = {"p": p[best].detach(), "u": u[best].detach(), "g": g[best].detach()}
        order = torch.argsort(current["p"])
        solutions.append({"error": loss[best].item(), "f0": current["p"].exp()[order].tolist(),
                          "code": torch.tanh(current["u"])[order].tolist(), "log_gain": current["g"][order].tolist()})
    return solutions


def choose(solutions, ratio):
    """Add a voice only when it cuts the error to below ratio x the error without it."""
    pick = solutions[0]
    for nxt in solutions[1:]:
        if nxt["error"] < ratio * pick["error"]:
            pick = nxt
        else:
            break
    return pick


def voice_spectra(net, solution):
    with torch.no_grad():
        return decode_voices(net, torch.tensor([solution["f0"]]), torch.tensor([solution["code"]]),
                             torch.tensor([solution["log_gain"]]))[0].numpy()


def resynthesise(net, f0, code, log_gain, samples, rng):
    """Sound output: one decoded voice, played alone."""
    out = np.zeros(samples)
    t = np.arange(samples) / RATE
    with torch.no_grad():
        for h in range(1, int(TOP_HZ / f0) + 1):
            loud = net(torch.tensor([code], dtype=torch.float32), torch.tensor([h * f0], dtype=torch.float32)).item()
            out += math.exp(loud + log_gain) * np.sin(2 * np.pi * h * f0 * t + rng.uniform(0, 2 * np.pi))
    return out


# ---- scheme output: is the decoded pitch on a fixed grid? -------------------------
def grid_spectrum(cents, seed=12345, low=40.0, high=400.0, steps=400, surrogates=300):
    """Same test as the page's gridSpectrum. cents: list with None where there is no pitch."""
    units, cur = [], None
    for c in cents:
        if c is None:
            cur = None
            continue
        if cur is None or abs(c - np.mean(cur)) > 40:
            cur = []
            units.append(cur)
        cur.append(c)
    vals = np.array([c for u in units for c in u])
    out = {"status": "ok", "units": len(units)}
    if len(vals) < 200 or len(units) < 6:
        out["status"] = "too-little"; return out
    spread = np.percentile(vals, 95) - np.percentile(vals, 5)
    if spread < 300:
        out["status"] = "too-narrow"; return out
    d_max = min(high, spread / 3)
    inv = np.linspace(1 / d_max, 1 / low, steps)
    omega = 2 * np.pi * inv
    Z = np.stack([np.exp(1j * np.outer(omega, u)).sum(1) for u in units])        # [units, steps]
    R = np.abs(Z.sum(0)) / len(vals)
    rng = np.random.default_rng(seed)
    shifts = rng.uniform(0, 4000, (surrogates, len(units)))
    maxes = np.array([(np.abs((Z * np.exp(1j * np.outer(s, omega))).sum(0)) / len(vals)).max() for s in shifts])
    k = int(np.argmax(R >= 0.9 * R.max()))
    while k < steps - 1 and R[k + 1] > R[k]:
        k += 1
    out.update(best_delta=float(1 / inv[k]), best_R=float(R[k]), peak=float(R.max()),
               p=float((1 + (maxes >= R.max()).sum()) / (1 + surrogates)))
    out["found"] = out["p"] <= 0.01
    return out
