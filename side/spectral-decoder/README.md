# Trained spectral decoder (synthetic voices only)

A decoder maps a small code for one voice (pitch, loudness, three numbers for
the voice's colour) to that voice's spectrum. The colour part is a small
network trained on 5,500 single-voice spectra. A mixture is the sum of decoded
voices, and decoding a spectrum means searching for the number of voices and
the codes whose decoded sum reproduces it. Three outputs come from the codes:
the pitches, each voice's sound re-synthesised alone, and a grid test (which
quantization grid, if any) on the decoded pitch track.

Run: `python3 experiment.py` (about 26 minutes on 2 cores; needs PyTorch).
Numbers below are from `results.json`; the full log is `run_log.txt`.

## Results on the frozen test set (30 mixtures per row)

| mixture | count right | pitches within 50 cents | hand-written counter, count right |
|---|---|---|---|
| 1 voice | 30/30 | 30/30 | 30/30 |
| 2 voices | 29/30 | 60/60 | 18/30 |
| 3 voices | 30/30 | 88/90 | 1/30 |
| 2 voices an octave apart | 20/30 | 51/60 | 0/30 |

One threshold (how much a new voice must cut the error) was tuned on a
separate dev set: 0.7, chosen from 0.3 to 0.9, not on the edge of that range.

Sound: for 29 two-voice mixtures decoded correctly, each decoded voice's
spectrum is a median 0.7 dB from that voice recorded alone; the undivided
mixture is 8.4 dB away. `example_*.wav` is one mixture and its two decoded
voices.

Scheme (3 single-voice clips per cell, grid test on the decoded pitch):

| clip | natural | instant correction | 30 ms correction |
|---|---|---|---|
| speech-like glides | 0/3 grid | 3/3 | 0/3 |
| held notes off any grid | 0/3 | 3/3 | 2/3 |
| sung in tune, straight | 0/3 | 2/3 | 3/3 |

Decoded pitch is a median 0.2 to 1.7 cents from the truth.

## What these numbers do not show

- The test voices come from the same formula family the decoder was trained
  on (smooth colour, exact overtones, steady pitch within a slice). Real
  voices break all three, so this is an upper bound, not a forecast.
- The hand-written counter (`../voice-count`) was built and tuned for
  different test sounds; its low scores here are partly that mismatch.
- The octave result rests on one assumption: a single voice's overtones fall
  away smoothly. A real single voice with a strong second overtone would be
  read as two voices an octave apart.
- The scheme rows have 3 clips each, too few for rates. Gentle correction on
  speech was missed (0/3); the page's own pitch tracker caught 7/8.
- A decoder like this always returns some answer. Nothing here has been run
  on a real recording.
