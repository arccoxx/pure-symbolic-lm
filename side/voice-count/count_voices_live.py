"""Count simultaneous pitched voices from the microphone, live.

Setup (once):
    pip install numpy sounddevice matplotlib

Run (keep count_voices.py and voice_picture.py in the same folder):
    python3 count_voices_live.py                 # default microphone
    python3 count_voices_live.py --list          # show the audio inputs and their numbers
    python3 count_voices_live.py --device 3      # use input number 3
    python3 count_voices_live.py --show          # also open a window: spectrogram of the last 8 seconds with
                                                 # each voice coloured, blue = low, pink = high (needs matplotlib)
Stop with Ctrl+C.

Twice a second it prints how many different pitches it hears in the last second of sound, and their
note names. The counting is the same as count_voices.py, so the same limits apply: it counts
pitches, not people; unison and exact octaves read as one; quiet voices are missed; anything with
a pitch (an instrument, a kettle, a hum from a fan) is counted; and on ordinary speech, which glides
instead of holding notes, the numbers jump around and mean little. It listens only; nothing is saved.

The counting logic is tested on simulated audio. The microphone capture itself could not be tested
where this was written (no sound hardware), so if it fails to start, run --list and pick a device.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time

import numpy as np

import count_voices

WINDOW_SECONDS = 1.0             # how much recent sound each reading looks at
UPDATE_SECONDS = 0.5
PICTURE_SECONDS = 8.0            # how much sound the --show window displays
MIN_LEVEL_DB = -55.0             # below this the room is treated as silent (0 dB = full scale)


class LiveCounter:
    """Holds the last second of audio and turns it into a reading. No audio device needed to use it."""

    def __init__(self, rate: int, window_seconds: float = WINDOW_SECONDS):
        self.rate = rate
        self.buffer = collections.deque(maxlen=int(rate * window_seconds))

    def feed(self, samples) -> None:
        self.buffer.extend(np.asarray(samples, dtype=np.float64).ravel())

    def ready(self) -> bool:
        return len(self.buffer) == self.buffer.maxlen

    def reading(self) -> dict:
        """{'count': how many pitches, 'pitches': their Hz, 'level_db': loudness of the window}"""
        audio = np.fromiter(self.buffer, dtype=np.float64, count=len(self.buffer))
        level = 10 * np.log10(float(np.mean(audio ** 2)) + 1e-30)
        if not self.ready() or level < MIN_LEVEL_DB:
            return {"count": 0, "pitches": [], "level_db": level}
        result = count_voices.analyse(audio, self.rate)
        counts = [c for c in result["counts"] if c > 0]
        if not counts:
            return {"count": 0, "pitches": [], "level_db": level}
        count = int(np.median(counts))                                  # the typical count across the window
        slices = [p for p in result["pitches"] if len(p) == count]
        pitches = [float(np.median([s[i] for s in slices])) for i in range(count)] if slices else []
        return {"count": count, "pitches": pitches, "level_db": level}


def redraw(history: "LiveCounter", axis) -> list[dict]:
    """Draw the coloured spectrogram of everything in ``history`` onto ``axis``."""
    import voice_picture
    audio = np.fromiter(history.buffer, dtype=np.float64, count=len(history.buffer))
    return voice_picture.draw(audio, history.rate, count_voices.analyse(audio, history.rate), ax=axis,
                              title=f"Last {len(audio) / history.rate:.0f} seconds")


def describe(reading: dict) -> str:
    if reading["count"] == 0:
        return f"0 pitches   (level {reading['level_db']:.0f} dB)"
    notes = ", ".join(f"{count_voices.note_name(p)} {p:.0f} Hz" for p in reading["pitches"])
    word = "pitch" if reading["count"] == 1 else "pitches"
    return f"{reading['count']} {word}: {notes}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Count simultaneous pitched voices from the microphone.")
    parser.add_argument("--device", type=int, help="input device number (see --list)")
    parser.add_argument("--list", action="store_true", help="list audio devices and exit")
    parser.add_argument("--rate", type=int, default=22050, help="sample rate to request (default 22050)")
    parser.add_argument("--show", action="store_true", help="open a window with the coloured spectrogram of the last 8 seconds")
    args = parser.parse_args(argv)
    try:
        import sounddevice as sd
    except ImportError:
        print("This needs the sounddevice package:  pip install sounddevice", file=sys.stderr)
        return 1
    if args.list:
        print(sd.query_devices())
        return 0
    counter = LiveCounter(args.rate)
    history = LiveCounter(args.rate, window_seconds=PICTURE_SECONDS) if args.show else None

    def on_audio(indata, frames, when, status):          # called by the sound system with each new block
        counter.feed(indata[:, 0])
        if history is not None:
            history.feed(indata[:, 0])

    axis = None
    if args.show:
        import matplotlib.pyplot as plt
        plt.ion()
        _figure, axis = plt.subplots(figsize=(12, 6))

    print("Listening. Stop with Ctrl+C.")
    try:
        with sd.InputStream(samplerate=args.rate, channels=1, device=args.device, callback=on_audio):
            while True:
                if axis is None:
                    time.sleep(UPDATE_SECONDS)
                else:
                    plt.pause(UPDATE_SECONDS)                   # keeps the window responsive while waiting
                if counter.ready():
                    print(time.strftime("%H:%M:%S"), describe(counter.reading()), flush=True)
                if axis is not None and len(history.buffer) > args.rate:
                    redraw(history, axis)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as error:                           # wrong device, unsupported rate, no microphone
        print(f"Could not open the microphone: {error}\nTry --list, then --device N, or --rate 44100 or 48000.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
