# Waves as the nonlinearity, and spike waves

Question: can a model built from waves and no trained neurons be nonlinear enough to learn, and would trains of spikes work as well as sine waves?

Every model below projects the input onto random directions, passes each projection through one fixed waveform, and fits a linear readout in closed form. Nothing else is trained. The frequency scale and ridge strength are chosen per waveform on a validation split. Test scores, mean ± standard deviation over five seeds:

**Surface regression (R²)**

| waveform | 50 features | 200 | 800 |
|---|---|---|---|
| sine | 0.990 ± 0.001 | 0.989 ± 0.001 | 0.990 ± 0.001 |
| spike train | 0.985 ± 0.004 | 0.989 ± 0.001 | 0.989 ± 0.001 |
| square wave | 0.920 ± 0.015 | 0.974 ± 0.003 | 0.982 ± 0.001 |
| ReLU | 0.972 ± 0.007 | 0.988 ± 0.000 | 0.989 ± 0.001 |
| none (linear) | 0.309 ± 0.026 | 0.309 ± 0.025 | 0.310 ± 0.027 |

**Two spirals (accuracy)**

| waveform | 50 features | 200 | 800 |
|---|---|---|---|
| sine | 1.000 ± 0.001 | 0.999 ± 0.001 | 1.000 ± 0.000 |
| spike train | 0.997 ± 0.003 | 1.000 ± 0.001 | 1.000 ± 0.000 |
| square wave | 0.979 ± 0.015 | 0.997 ± 0.004 | 1.000 ± 0.000 |
| ReLU | 0.985 ± 0.024 | 1.000 ± 0.000 | 1.000 ± 0.001 |
| none (linear) | 0.628 ± 0.020 | 0.628 ± 0.020 | 0.628 ± 0.020 |

**Chaotic time series, six steps ahead (R², trained on the past, tested on the future)**

| waveform | 50 features | 200 | 800 |
|---|---|---|---|
| sine | 0.992 ± 0.002 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| spike train | 0.909 ± 0.020 | 0.993 ± 0.001 | 0.998 ± 0.002 |
| square wave | 0.800 ± 0.016 | 0.897 ± 0.011 | 0.959 ± 0.005 |
| ReLU | 0.989 ± 0.002 | 0.996 ± 0.001 | 0.997 ± 0.001 |
| none (linear) | 0.973 ± 0.001 | 0.973 ± 0.001 | 0.973 ± 0.001 |

What it shows:

- Waves are enough. A wave of the input is a nonlinear function of the input, and the linear model's scores (0.31, 0.63) show how much that matters on the first two tasks.
- Spike trains work. They match sine once there are 200 features. With 50 features they are behind on the time series (0.909 against 0.992), because a narrow pulse responds to a thin slice of its input and it takes more pulses to cover the space.
- Square waves are the weakest: they throw away everything except the sign.
- Sine is never worse than ReLU here and is better at small sizes. These are three small tasks, so that is an observation and not a law.

Two cautions. First, a unit that computes `cos(w·x + b)` is a neuron with a cosine in place of the usual activation, so "no neurons" describes the waveform and not the architecture. This family is known as random Fourier features (Rahimi and Recht, 2007). Second, nothing here tests depth, trained frequencies, or large data, which is where trained networks pull ahead.

Run: `python3 wave_vs_spike.py` (needs numpy, about a minute). Raw scores are in `wave_vs_spike_results.json`.
