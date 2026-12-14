"""The voice counter is checked on synthetic singers whose number is known."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "voice-count"))

try:
    import numpy as np
except ImportError:
    np = None

RATE = 22050


def singer(pitch, seconds=2.0, loudness=1.0, vibrato_hz=5.5, seed=0):
    """A harmonic voice with vibrato and a vowel-like spectral shape."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    wobble = 1 + 0.008 * np.sin(2 * np.pi * (vibrato_hz + 0.4 * seed) * t + rng.uniform(0, 6.28))
    phase = 2 * np.pi * np.cumsum(pitch * wobble) / RATE
    out = np.zeros_like(t)
    for h in range(1, 40):
        f = pitch * h
        if f > 5000:
            break
        formants = sum(math.exp(-0.5 * ((f - c) / w) ** 2) for c, w in ((600 + 40 * seed, 250), (1300 + 90 * seed, 300), (2600, 400)))
        out += (0.25 / h + formants) * np.sin(h * phase + rng.uniform(0, 6.28))
    return loudness * out / np.abs(out).max()


@unittest.skipIf(np is None, "numpy not installed")
class Counting(unittest.TestCase):
    def count(self, pitches, loudness=None, noise=0.003):
        import count_voices
        loudness = loudness or [1.0] * len(pitches)
        mix = sum(singer(p, loudness=l, seed=i) for i, (p, l) in enumerate(zip(pitches, loudness))) if pitches else np.zeros(2 * RATE)
        mix = mix + noise * np.random.default_rng(9).standard_normal(len(mix))
        return count_voices.analyse(mix, RATE)

    def test_one_two_and_three_singers(self):
        cases = {(110.0,): 1, (277.2,): 1, (523.3,): 1, (110.0, 277.2): 2, (146.8, 233.1): 2, (130.8, 196.0): 2,
                 (98.0, 185.0, 329.6): 3}
        for pitches, expected in cases.items():
            result = self.count(list(pitches))
            self.assertEqual(result["most_at_once_sustained"], expected, pitches)
            self.assertGreater(result["share_of_voiced_time"].get(expected, 0), 0.8, pitches)

    def test_four_singers_are_undercounted_not_overcounted(self):
        got = self.count([87.3, 155.6, 261.6, 415.3])["most_at_once_sustained"]
        self.assertIn(got, (3, 4))                       # a known limit: the fourth voice is often missed

    def test_never_overcounts_on_random_mixtures(self):
        rng = np.random.default_rng(0)
        right = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
        for _ in range(40):
            n = int(rng.integers(1, 4))
            pitches = sorted(float(v) for v in rng.uniform(85, 500, n))
            if any(abs(1200 * math.log2(b / a)) < 150 for a, b in zip(pitches, pitches[1:])):
                continue
            got = self.count(pitches, loudness=[float(v) for v in rng.uniform(0.6, 1.0, n)])["most_at_once_sustained"]
            self.assertLessEqual(got, n, pitches)
            right[n][0] += got == n; right[n][1] += 1
        self.assertEqual(right[1][0], right[1][1])
        self.assertGreaterEqual(right[2][0], right[2][1] - 1)
        self.assertGreaterEqual(right[3][0], right[3][1] // 2)

    def test_loud_noise_under_two_singers(self):
        self.assertEqual(self.count([110.0, 277.2], noise=0.2)["most_at_once_sustained"], 2)

    def test_a_quieter_second_singer_is_still_counted(self):
        self.assertEqual(self.count([123.5, 311.1], loudness=[1.0, 0.5])["most_at_once_sustained"], 2)
        self.assertEqual(self.count([123.5, 311.1], loudness=[1.0, 0.25])["most_at_once_sustained"], 1)    # a known limit

    def test_reported_pitches_are_the_right_ones(self):
        result = self.count([110.0, 277.2])
        middle = result["pitches"][len(result["pitches"]) // 2]
        self.assertEqual(len(middle), 2)
        self.assertAlmostEqual(middle[0], 110.0, delta=110.0 * 0.03)
        self.assertAlmostEqual(middle[1], 277.2, delta=277.2 * 0.03)

    def test_noise_and_silence_count_as_nobody(self):
        import count_voices
        noise = np.random.default_rng(1).standard_normal(2 * RATE) * 0.2
        self.assertEqual(count_voices.analyse(noise, RATE)["most_at_once_sustained"], 0)
        self.assertEqual(count_voices.analyse(np.zeros(2 * RATE), RATE)["most_at_once_sustained"], 0)

    def test_known_blind_spots_are_real(self):
        self.assertEqual(self.count([110.0, 220.0])["most_at_once_sustained"], 1)      # exact octave reads as one
        self.assertEqual(self.count([196.0, 196.0])["most_at_once_sustained"], 1)      # unison reads as one

    def test_wav_reading_round_trip(self):
        import tempfile, wave, count_voices
        data = (singer(220.0, seconds=1.0) * 20000).astype(np.int16)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "a.wav")
            with wave.open(path, "wb") as f:
                f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(data.tobytes())
            samples, rate = count_voices.read_wav(path)
            self.assertEqual(rate, RATE)
            self.assertEqual(count_voices.analyse(samples, rate)["most_at_once_sustained"], 1)
            self.assertEqual(count_voices.main([path]), 0)


if __name__ == "__main__":
    unittest.main()
