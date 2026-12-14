"""Draw a spectrogram with each detected voice's overtone ladder in its own colour.

Low pitches are drawn in shades of blue and high pitches in shades of pink, a different shade for each
held pitch ("track"), so they can be counted by eye. A track is one pitch held over time: a singer who
moves to a new note starts a new track and gets a new shade, so the number of tracks is not the number
of people. The number to read is "at most N at once". "Low" and "high" are decided by pitch alone (below or above
165 Hz, about E3). That is NOT the same as male and female: a tenor and an alto overlap, a man singing
falsetto reads as high, and a woman with a low voice reads as low. The picture shows pitch ranges.

Used by count_voices.py (--picture) and count_voices_live.py (--show). Needs matplotlib.
"""

from __future__ import annotations

import math

import numpy as np

import count_voices

SPLIT_HZ = 165.0
BLUES = ["#1565c0", "#4fc3f7", "#0d2f6e", "#26a69a", "#7986cb", "#00acc1"]
PINKS = ["#d81b60", "#ff8ab8", "#8e0f4f", "#ff5c8a", "#c2185b", "#f8a5c2"]
TOP_HZ = 3000.0
LINK_CENTS = 60.0                # a pitch within this of a track's last pitch continues that track
GAP_SECONDS = 1.0                # a track may vanish this long and still be the same voice
MIN_TRACK_SECONDS = 0.5          # shorter tracks are blips and are not drawn or counted


def link_tracks(result: dict) -> list[dict]:
    """Join slice-by-slice pitches into voices. Each track: times, pitches, median pitch, kind, colour, label."""
    hop = count_voices.HOP_SECONDS
    open_tracks: list[dict] = []
    done: list[dict] = []
    for t, pitches in zip(result["times"], result["pitches"]):
        free = list(pitches)
        for track in sorted(open_tracks, key=lambda tr: -len(tr["times"])):       # long-lived tracks choose first
            if not free:
                break
            last = track["pitches"][-1]
            best = min(free, key=lambda p: abs(math.log2(p / last)))
            if abs(1200 * math.log2(best / last)) <= LINK_CENTS:
                track["times"].append(t); track["pitches"].append(best); free.remove(best)
        for p in free:
            open_tracks.append({"times": [t], "pitches": [p]})
        still = []
        for track in open_tracks:
            (still if t - track["times"][-1] <= GAP_SECONDS else done).append(track)
        open_tracks = still
    tracks = [tr for tr in done + open_tracks if tr["times"][-1] - tr["times"][0] + hop >= MIN_TRACK_SECONDS]
    tracks.sort(key=lambda tr: (tr["times"][0], tr["pitches"][0]))
    low = high = 0
    for track in tracks:
        track["median"] = float(np.median(track["pitches"]))
        if track["median"] < SPLIT_HZ:
            track["kind"], track["colour"] = "low", BLUES[low % len(BLUES)]
            low += 1; number = low
        else:
            track["kind"], track["colour"] = "high", PINKS[high % len(PINKS)]
            high += 1; number = high
        track["label"] = f"{track['kind']} pitch {number}: {count_voices.note_name(track['median'])}, {track['median']:.0f} Hz"
    return tracks


def most_at_once(tracks: list[dict]) -> int:
    """The largest number of tracks sounding in the same slice."""
    tally: dict = {}
    for track in tracks:
        for t in track["times"]:
            tally[round(t, 3)] = tally.get(round(t, 3), 0) + 1
    return max(tally.values()) if tally else 0


def draw(samples, rate: int, result: dict, ax=None, path: str | None = None, title: str | None = None):
    """Spectrogram in grey with every voice's ladder in its colour. Give ``path`` to save a PNG."""
    import matplotlib
    if path is not None and ax is None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = None
    if ax is None:
        figure, ax = plt.subplots(figsize=(13, 6.5), dpi=110)
    else:
        ax.clear()
    n_fft = 1 << int(round(math.log2(0.093 * rate)))
    hop = max(1, int(0.02 * rate))
    samples = np.asarray(samples, dtype=np.float64)
    if len(samples) < n_fft:
        samples = np.concatenate([samples, np.zeros(n_fft - len(samples))])
    window = np.hanning(n_fft)
    starts = np.arange(0, len(samples) - n_fft + 1, hop)
    top = int(TOP_HZ / (rate / n_fft))
    grid = np.stack([np.abs(np.fft.rfft(samples[s:s + n_fft] * window))[:top] for s in starts], axis=1)
    db = 20 * np.log10(grid + 1e-9)
    db = np.clip(db - db.max(), -70, 0)
    ax.imshow(db, origin="lower", aspect="auto", cmap="Greys", vmin=-70, vmax=0,
              extent=[0, len(samples) / rate, 0, top * rate / n_fft])
    centre = n_fft / 2 / rate                                # the analysis slices are stamped at their start
    tracks = link_tracks(result)
    for track in tracks:
        times = np.array(track["times"]) + count_voices.WINDOW_SECONDS / 2
        pitch = np.array(track["pitches"])
        breaks = np.where(np.diff(times) > count_voices.HOP_SECONDS * 1.5)[0] + 1
        for seg_t, seg_p in zip(np.split(times, breaks), np.split(pitch, breaks)):
            for h in range(1, int(TOP_HZ / track["median"]) + 1):
                ax.plot(seg_t, seg_p * h, color=track["colour"], linewidth=3.2 if h == 1 else 1.1,
                        alpha=1.0 if h == 1 else 0.75, solid_capstyle="round",
                        label=track["label"] if h == 1 and seg_t[0] == times[0] else None)
    ax.set_xlabel("seconds"); ax.set_ylabel("frequency (Hz)")
    lows = sum(t["kind"] == "low" for t in tracks); highs = len(tracks) - lows
    heading = title or "Voices found"
    ax.set_title(f"{heading}: at most {most_at_once(tracks)} pitches at once; "
                 f"{lows} low tracks (blue), {highs} high tracks (pink)\n"
                 "thick line = a pitch, thin lines = its overtones. A singer who changes note starts a new track, "
                 "so tracks are not people.", fontsize=10)
    if tracks:
        ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax.set_ylim(0, TOP_HZ)
    if path is not None and figure is not None:
        figure.tight_layout(); figure.savefig(path); plt.close(figure)
    return tracks
