"""Count how many pitched voices sound at the same time in a recording.

    python3 count_voices.py recording.wav
    python3 count_voices.py recording.wav --csv pitches.csv
    python3 count_voices.py recording.wav --picture voices.png     # needs matplotlib and voice_picture.py

What it does. A sung or spoken voice is a ladder of overtones at whole multiples of its pitch.
For each short slice of the recording the script finds the strongest ladder, removes it, looks
for the next, and stops when nothing ladder-like is left. The number of ladders is the number of
different pitches sounding in that slice. It then reports how much of the time 1, 2, 3 ... pitches
were present, and the largest number that held for at least 0.3 seconds.

What it cannot do, so read the answer accordingly:
  - It counts PITCHES, not people. Two people on the same note count as one.
  - Two voices exactly an octave apart usually count as one, because the upper ladder sits on the lower.
  - A piano, guitar or violin is also a ladder and will be counted. Use it on voices alone.
  - Heavy reverb, distortion and loud noise produce false extra pitches.
  - A voice at a quarter of the loudness of another is missed.
  - Four or more voices are usually undercounted.

How well it works, measured on synthetic singers with vibrato (side/tests/test_voice_count.py):
1 voice right in 82 of 82 random trials, 2 voices 85 of 86, 3 voices 48 of 58, 4 voices 21 of 46.
In those 272 trials every error was an undercount; it never reported more voices than there were. It has NOT been validated on real recordings,
where reverb and consonants are harder; treat a count from a real recording as an estimate.

Needs numpy. WAV input only (convert other formats first).
"""

from __future__ import annotations

import argparse
import math
import sys
import wave

import numpy as np

F_MIN, F_MAX = 70.0, 1000.0          # range of pitches looked for (Hz); covers bass to soprano
TOP = 4000.0                         # overtones are read up to here
MAX_OVERTONES = 12
STEP_CENTS = 10                      # spacing of pitch candidates
HOP_SECONDS = 0.05
WINDOW_SECONDS = 0.186
MAX_VOICES = 6
RELATIVE_FLOOR = 0.30                # a further ladder must be at least this strong relative to the slice's first
SILENCE_DB = -45.0                   # slices this far below the loudest slice are treated as silent
FLATNESS_LIMIT = 0.2                 # spectral flatness above this is noise, not a voice (white noise is about 0.56)
COMPLETENESS = 0.75                  # share of a ladder's first 8 rungs that must stand above the background
WOBBLE = 0.012                       # how far an overtone may stray from its place, as a fraction (vibrato, tuning)
SUSTAIN_SECONDS = 0.3
DEBUG = False


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as f:
        channels, width, rate, frames = f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()
        raw = f.readframes(frames)
    if width == 1:
        data = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128
    elif width == 2:
        data = np.frombuffer(raw, np.int16).astype(np.float64) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        data = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float64) / (1 << 23)
    elif width == 4:
        data = np.frombuffer(raw, np.int32).astype(np.float64) / (1 << 31)
    else:
        raise ValueError(f"unsupported sample width: {width} bytes")
    return data.reshape(-1, channels).mean(axis=1), rate


def analyse(samples: np.ndarray, rate: int, max_voices: int = MAX_VOICES) -> dict:
    """Return per-slice pitch lists and a summary."""
    n_fft = 1 << int(round(math.log2(WINDOW_SECONDS * rate)))
    hop = max(1, int(HOP_SECONDS * rate))
    window = np.hanning(n_fft)
    if len(samples) < n_fft:
        samples = np.concatenate([samples, np.zeros(n_fft - len(samples))])
    starts = range(0, len(samples) - n_fft + 1, hop)
    bin_hz = rate / n_fft
    top_bin = int(min(TOP, rate / 2 - 20 * bin_hz) / bin_hz)
    low_bin = max(1, int(F_MIN / bin_hz) - 2)

    def reach(hz):
        """Half-width in bins of the band searched around an overtone at ``hz``: wider higher up, where vibrato
        moves an overtone further."""
        return np.maximum(1, np.ceil(WOBBLE * hz / bin_hz)).astype(int) + 1

    candidates = F_MIN * 2.0 ** (np.arange(0, int(1200 * math.log2(F_MAX / F_MIN)) + 1, STEP_CENTS) / 1200.0)
    harmonic = np.arange(1, MAX_OVERTONES + 1)
    ladder_hz = candidates[:, None] * harmonic[None, :]
    usable = ladder_hz <= top_bin * bin_hz
    ladder_bin = np.clip(np.rint(ladder_hz / bin_hz).astype(int), 1, top_bin)
    ladder_reach = reach(ladder_hz)
    widths = np.unique(ladder_reach)
    width_index = np.searchsorted(widths, ladder_reach)
    counts_per_candidate = np.maximum(usable.sum(axis=1), 1)
    half = np.array([np.argmin(np.abs(candidates - f / 2)) if f / 2 >= F_MIN else -1 for f in candidates])

    spectra = np.empty((len(starts), top_bin + 1))
    for i, s in enumerate(starts):
        spectra[i] = np.abs(np.fft.rfft(samples[s:s + n_fft] * window))[: top_bin + 1]
    power = spectra[:, low_bin:] ** 2
    level = 10 * np.log10(power.sum(axis=1) + 1e-30)
    flatness = np.exp(np.log(power + 1e-30).mean(axis=1)) / (power.mean(axis=1) + 1e-30)
    # loud enough, not digital silence, and peaky (noise has a flat spectrum, voices do not)
    voiced_slice = (level > level.max() + SILENCE_DB) & (level > -100.0) & (flatness < FLATNESS_LIMIT)

    def salience(mag):
        """Mean strength of the first overtones of every candidate pitch."""
        peaks = np.empty((len(widths), len(mag)))
        for j, w in enumerate(widths):                                   # running maximum over +-w bins
            padded = np.pad(mag, w)
            peaks[j] = np.max(np.lib.stride_tricks.sliding_window_view(padded, 2 * w + 1), axis=1)
        return np.where(usable, peaks[width_index, ladder_bin], 0.0).sum(axis=1) / counts_per_candidate

    def slots(mag, f0, n):
        """For the first n overtones of f0: (peak frequency / overtone number, peak height)."""
        out = []
        for h in range(1, n + 1):
            centre = h * f0
            if centre > top_bin * bin_hz:
                break
            b, w = int(round(centre / bin_hz)), int(reach(np.array(centre)))
            lo, hi = max(b - w, 1), min(b + w + 1, len(mag))
            j = lo + int(np.argmax(mag[lo:hi]))
            out.append((j * bin_hz / h, float(mag[j])))
        return out

    def refine(mag, f0):
        """Re-estimate the pitch from where its overtones actually are."""
        found = slots(mag, f0, 10)
        weight = sum(m for _, m in found)
        return f0 if weight <= 0 else sum(f * m for f, m in found) / weight

    def remove(mag, f0):
        """Zero the whole ladder of f0, every multiple up to TOP."""
        multiples = np.arange(1, int(top_bin * bin_hz / f0) + 1) * f0
        for b, w in zip(np.rint(multiples / bin_hz).astype(int), reach(multiples)):
            mag[max(b - w, 0): b + w + 1] = 0.0

    pitches: list[list[float]] = []
    for i in range(len(starts)):
        found: list[float] = []
        if voiced_slice[i]:
            mag = spectra[i].copy()
            floor = float(np.percentile(mag[low_bin:], 25))              # background level: the quiet quarter of the spectrum
            first = None
            for _ in range(max_voices):
                s = salience(mag)
                k = int(np.argmax(s))
                f0 = float(candidates[k])
                # A multiple of the real pitch? Step down to a half or a third only if the lower pitch's own
                # overtones (the ones the higher pitch does not share) are really there.
                stepped = True
                while stepped:
                    stepped = False
                    for divisor in (2, 3):
                        if f0 / divisor < F_MIN:
                            continue
                        lower = slots(mag, f0 / divisor, 12)
                        own = [m for n, (_, m) in enumerate(lower, start=1) if n % divisor]
                        shared = [m for n, (_, m) in enumerate(lower, start=1) if n % divisor == 0]
                        if shared and own and sum(own) / len(own) >= 0.5 * sum(shared) / len(shared):
                            f0, stepped = f0 / divisor, True
                            break
                f0 = refine(mag, refine(mag, f0))
                strength = sum(m for _, m in slots(mag, f0, MAX_OVERTONES)) / max(1, len(slots(mag, f0, MAX_OVERTONES)))
                rungs = slots(mag, f0, 8)
                complete = sum(m > 4 * floor for _, m in rungs) / max(1, len(rungs))
                if first is None:
                    first = strength
                elif strength < RELATIVE_FLOOR * first:
                    break
                if DEBUG:
                    print(f"   slice {i}: f0 {f0:.1f} strength {strength / first:.2f} complete {complete:.2f} floor {floor:.4f}")
                if complete < COMPLETENESS or len(rungs) < 4:           # a few stray peaks are not a voice
                    break
                if any(abs(1200 * math.log2(f0 / g)) < 60 for g in found):   # leftovers of a voice already counted
                    break
                found.append(f0)
                remove(mag, f0)
        pitches.append(sorted(found))

    counts = np.array([len(p) for p in pitches])
    smooth = counts.copy()
    for i in range(len(counts)):                                         # median of 5 slices removes one-slice blips
        smooth[i] = int(np.median(counts[max(0, i - 2): i + 3]))
    need = max(1, int(round(SUSTAIN_SECONDS / HOP_SECONDS)))
    sustained = 0
    for level_count in range(int(smooth.max()) if len(smooth) else 0, 0, -1):
        run = best = 0
        for c in smooth:
            run = run + 1 if c >= level_count else 0
            best = max(best, run)
        if best >= need:
            sustained = level_count
            break
    voiced = smooth > 0
    share = {int(c): float((smooth[voiced] == c).mean()) for c in np.unique(smooth[voiced])} if voiced.any() else {}
    return {"times": [s / rate for s in starts], "pitches": pitches, "counts": smooth.tolist(),
            "seconds": len(samples) / rate, "voiced_seconds": float(voiced.sum() * HOP_SECONDS),
            "share_of_voiced_time": share, "most_at_once_sustained": sustained}


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(hz: float) -> str:
    midi = int(round(69 + 12 * math.log2(hz / 440.0)))
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Count simultaneous pitched voices in a WAV file.")
    parser.add_argument("wav")
    parser.add_argument("--csv", help="write time and pitches of every slice to this file")
    parser.add_argument("--picture", help="save a spectrogram with each voice coloured (blue = low, pink = high) to this PNG")
    args = parser.parse_args(argv)
    samples, rate = read_wav(args.wav)
    result = analyse(samples, rate)
    print(f"{args.wav}: {result['seconds']:.1f} s, {result['voiced_seconds']:.1f} s with pitched sound")
    if not result["share_of_voiced_time"]:
        print("No pitched voice found.")
        return 0
    for count, share in sorted(result["share_of_voiced_time"].items()):
        print(f"  {count} pitch{'es' if count != 1 else ''} at once: {100 * share:.0f}% of the pitched time")
    print(f"Most pitches at once, held for at least {SUSTAIN_SECONDS} s: {result['most_at_once_sustained']}")
    print("This counts different pitches, not people: unison and exact octaves read as one.")
    if args.csv:
        with open(args.csv, "w") as f:
            f.write("seconds,count,pitches_hz,notes\n")
            for t, c, p in zip(result["times"], result["counts"], result["pitches"]):
                f.write(f"{t:.2f},{c},{' '.join(f'{x:.1f}' for x in p)},{' '.join(note_name(x) for x in p)}\n")
        print(f"Slice-by-slice pitches written to {args.csv}")
    if args.picture:
        import voice_picture
        tracks = voice_picture.draw(samples, rate, result, path=args.picture, title=args.wav)
        for track in tracks:
            print(f"  {track['label']}  ({track['times'][0]:.1f}-{track['times'][-1]:.1f} s)")
        print(f"Picture written to {args.picture}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
