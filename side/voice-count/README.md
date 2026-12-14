# Counting simultaneous voices

`count_voices.py` reads a WAV file and reports how many different pitches sound at once, slice by slice. It needs only numpy.

    python3 count_voices.py recording.wav
    python3 count_voices.py recording.wav --csv pitches.csv

Each voice is a ladder of overtones at whole multiples of its pitch. The script finds the strongest ladder in each 50 ms slice, removes it, and looks again until nothing ladder-like is left.

Measured on synthetic singers with vibrato and vowel-like spectra, random pitches and loudness:

| singers | counted correctly |
|---:|---|
| 1 | 82 of 82 |
| 2 | 85 of 86 |
| 3 | 48 of 58 |
| 4 | 21 of 46 |

Every error in those 272 trials was an undercount; it never reported more voices than there were.

Limits, all confirmed by tests: it counts pitches, not people, so unison reads as one; two voices exactly an octave apart read as one; a voice at a quarter of another's loudness is missed; four or more are usually undercounted; instruments with pitch are counted as voices. It has not been validated on real recordings, so a count from one is an estimate. If you use it to test a hunch, write down the number you expect before you run it.
