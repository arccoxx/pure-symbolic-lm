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

## Live, and with a picture

    pip install numpy sounddevice matplotlib
    python3 count_voices_live.py              # prints the count twice a second from the microphone
    python3 count_voices_live.py --show       # also opens a window with the coloured spectrogram of the last 8 seconds
    python3 count_voices.py recording.wav --picture voices.png

In the picture, low pitches (below 165 Hz) are shades of blue and high pitches are shades of pink, one shade per held pitch. Pitch range is not sex: a tenor and an alto overlap. A singer who changes note starts a new track with a new shade, so the number of tracks is not the number of people; read "at most N at once".

More measurements on synthetic singers: two voices a third, fourth, fifth, sixth, tenth or twelfth apart were counted correctly in 12 of 12 trials each; exactly an octave apart, 5 of 12 (the rest read as one). Three-voice major chords: 24 of 30, the rest undercounted. In dense chords the picture can also show a short false track.

The live counting logic is tested on simulated audio blocks. The microphone capture and the live window were written without sound hardware and have not been run on a real device.

## In a browser, nothing to install

`voice-counter.html` is the same counter as one web page. Save it, open it in Chrome, and either choose a recording or press "Listen with the microphone". It has three ways of counting (at most two voices, any number up to six, or test a chosen number) and a table of how likely each number of voices is, worked out from the synthetic trials. On the same WAV file it gives exactly the same slice-by-slice counts as `count_voices.py`. The microphone path was tested in Chromium with a simulated microphone, not with a real one.

The page can also draw the frequency axis with note spacing (every octave the same height, labelled C2 to C7) or even spacing in Hz, and it names the notes sounding in each stretch along the top, with a chord name when they form a common chord. The names come from the detected pitches. On a synthetic test of three singers, A minor, a fifth and a single note were named correctly; A major was named correctly for part of its time and read as "A C# E F" for the rest, because of one false line.

## Pitch-correction check (`pitch-correction-check.html`)

A separate page that asks one question of a recording: is the pitch locked onto
exact notes, the mark hard pitch correction leaves? Open it in Chrome, record
10 seconds from the microphone or open an audio file.

It tracks one voice's pitch every 10 ms and reports two numbers: the share of
pitched time within 6 cents of a note (standard tuning, A = 440 Hz), and the
typical wobble inside held notes. "Locked" needs 60% or more on a note and a
wobble of 3 cents or less.

Self-test (`node pitch_correction_selftest.js pitch-correction-check.html`),
synthetic voices only, 8 s each, 30 dB noise:

| synthetic voice | natural | instant correction | 30 ms correction |
|---|---|---|---|
| speech-like glides | 0/8 locked | 8/8 locked | 0/8 locked |
| sung, vibrato | 0/8 | 8/8 | 2/8 |
| sung, straight | 0/8 | 8/8 | 8/8 |

So it says "locked" for every instantly corrected example and "not locked" for
every natural one, and it misses gentler correction on speech and vibrato.
Steady test tones are tracked to within 0.1 cent. Not yet tried on real
recordings, corrected or not; "locked" also fits any electronic tone.

### Grid spectrum (same page)

Tests every fixed grid spacing from 40 to 400 cents at once: for a spacing D it
averages e^(2 pi i x / D) over the pitch values x. Chance level comes from 300
surrogates in which each stable stretch of pitch is slid by a random amount.
A grid is reported at p <= 0.01. The "pull" is the strength a of the soft
quantizer S(x) = x - a (D / 2 pi) sin(2 pi x / D) that would produce the
measured peak from grid-free pitch (J1(a) = peak height).

Self-test (`node grid_spectrum_selftest.js pitch-correction-check.html`),
synthetic voices, 8 runs each:

| synthetic voice | natural | instant correction | 30 ms correction |
|---|---|---|---|
| speech-like glides | 0/8 grid | 8/8 | 7/8 |
| held notes off any grid | 0/8 | 8/8 | 5/8 |
| sung in tune, vibrato | 0/8 | 8/8 | 6/8 |
| sung in tune, straight | 1/8 | 8/8 | 8/8 |

A non-integer grid (61.8 cents) was found at 62.0. A half-strength pull was
missed. Limits: in-tune singing is itself on the 100-cent grid, so a grid on
singing is not evidence of correction; a moving grid cannot be detected at
all; when several grids are nested only the strongest is reported. Not yet
tried on real recordings.
