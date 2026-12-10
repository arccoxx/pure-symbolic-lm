# solomonoff-models

Ray Solomonoff's models of induction, in the forms that can be run. One interface for all of them: give it a sequence, ask what comes next.

## Report

**Can the intractable sum be synthesised instead of computed?** Partly, and the part that works is worth having. The part that does not work cannot be made to work by any method, digital, analog or learned.

Solomonoff's predictor weighs every program that could have produced the data, shorter programs more:

    M(x) = sum of 2^(-length of p) over all programs p whose output starts with x

It predicts the next bit as `M(x1) / M(x)`. For data from any computable source it makes a bounded total error: the expected sum of squared prediction errors over the whole infinite sequence is at most `(ln 2 / 2) × K`, where K is the bits needed to describe the source. No other known method has a guarantee that general. It is also not computable: to evaluate the sum you would have to know which programs halt.

This package measures three ways of getting the sum without doing the sum.

**1. Collapse by structure. Works exactly.** Context-tree weighting mixes every tree-shaped Markov model up to depth D. There are more than 2^(2^(D-1)) of them, and a recursion over D+1 nodes gives the exact mixture for each new bit. The test suite checks the recursion against the brute-force sum over every tree (1, 2, 5 and 26 trees at depths 0 to 3) to 12 decimal places. On 5,000 bits from a two-bit-history source with entropy 0.734 bits per bit, depth-12 weighting scores 0.740, the same as the correct fixed-order model (0.739), without being told the order.

**2. Collapse by redundancy. Works, and is large.** Most programs do the same thing as some shorter program. In the small universal language used here:

| program length up to | programs that print something | distinct outputs (first 32 bits) |
|---:|---:|---:|
| 5 | 1,314 | 45 |
| 6 | 6,822 | 100 |
| 7 | 35,588 | 262 |
| 8 | 187,013 | 720 |

So the mixture over 187,013 programs is a mixture over 720 behaviours. Each extra instruction multiplies the programs by about 5 and the behaviours by between 2 and 3. That is slower, and still exponential.

**3. Train a network to imitate the mixture. Works inside its training data and fails outside it.** Networks were trained on outputs of programs of up to 5 instructions, drawn by prior weight, then scored in bits per 32-bit sequence (lower is better; 32.00 is a coin flip):

| model | A: fresh draws from the same prior | B: sequences only longer programs write |
|---|---:|---:|
| coin flip | 32.00 | 32.00 |
| KT estimator | 6.87 | 27.35 |
| context-tree weighting, depth 8 | 4.10 | 17.36 |
| exact mixture, programs ≤ 5 | 0.95 | infinite |
| exact mixture, programs ≤ 8 | 0.95 | 17.58 |
| MLP on the last 16 bits, trained on ≤ 5 | 0.96 | 36.39 |
| GRU, trained on ≤ 5 | 0.96 | 47.75 |
| transformer, trained on ≤ 5 | 1.03 | 51.27 |
| GRU, trained on ≤ 8 | 0.96 | 26.90 |

On A the networks match the exact mixture (0.96 against 0.95). That is the result of Grau-Moya et al. (2024) in miniature: minimising log loss on sampled program outputs converges to the mixture. On B all three are worse than a coin flip. They did not learn "prefer short programs"; they learned the 45 outputs they saw and are confidently wrong elsewhere. Training on the longer programs helps (26.90) and still falls well short of the exact answer (17.58), because a program that costs K bits is drawn about once in 2^K samples. The work did not go away. It moved from prediction time to making the training data.

One run, one seed, 3,000 training steps, small networks. Larger networks and more data will move the numbers. They will not remove the 2^K.

**What assumptions break.** Solomonoff induction does without three things ordinary machine learning leans on: it does not assume the data are independent draws, it does not fix a model family in advance, and it has no separate training and test phase (one bound covers every prediction it will ever make). It pays for that with computability. The assumption that breaks in the "synthesise it instead" idea is that the cost lives in the summation. It lives in running the programs. A physical device that returned M(x) to guaranteed accuracy would decide the halting problem, and noise limits how many digits any analog device can hold. What synthesis can do is collapse a sum that has structure (1), exploit repeated work (2), or memorise a region you paid to explore (3).

**The bound, checked.** Five sources with description lengths 1, 2, 3, 4, 4 bits; measured total squared error against the bound `(ln 2 / 2) × K`:

| K bits | bound | measured (1,500 runs of 300 bits) |
|---:|---:|---:|
| 1 | 0.347 | 0.220 |
| 2 | 0.693 | 0.536 |
| 3 | 1.040 | 0.896 |
| 4 | 1.386 | 1.223 |
| 4 | 1.386 | 1.119 |

## Install

    pip install -e side/solomonoff-models            # standard library only
    pip install -e "side/solomonoff-models[neural]"  # adds PyTorch for NeuralPredictor

## Use

```python
from solomonoff_models import ContextTreeWeighting, UniversalMixture, LevinSearch, BayesMixture, MarkovModel, KTEstimator

model = ContextTreeWeighting(depth=8).fit("011011011011011")
model.predict_proba()          # {0: 0.88, 1: 0.12}   the next bit is probably 0
model.predict()                # 0
model.update(0)                # read one more bit
model.score("0110" * 50)       # bits per symbol on a sequence, read from scratch
model.generate(20, seed=1)     # continue the sequence

text = ContextTreeWeighting(depth=16).fit(b"any bytes work too")
```

The universal mixture, with its reasons:

```python
u = UniversalMixture(max_length=6).fit("0010010010")
u.p_one()                      # 0.0
u.explanations(2)              # [{'program': '..+.+', 'bits': 18.92, 'programs_agreeing': ..., 'share': ...}, ...]
u.complexity()                 # description length of the data in this language, in bits

u.fit("0110100110010110").complexity()   # inf: no program this short writes it, and the model says so
```

Find a program for a sequence:

```python
LevinSearch(max_length=7).search("0001000100010001")
# {'program': '.>.+<', 'bits': 18.92, 'steps': 38, 'phase': 25, 'total_steps': 232705, 'kt': 24.17}
```

Mix your own models, and get Solomonoff's bound for them:

```python
mix = BayesMixture([KTEstimator(), MarkovModel(1), MarkovModel(4)], complexity_bits=[1, 2, 2])
mix.fit(data).posterior()      # belief in each model
mix.error_bound(1)             # total squared error allowed if model 1 is the truth
```

A network stand-in (needs PyTorch):

```python
from solomonoff_models.neural import NeuralPredictor, prior_sampler
net = NeuralPredictor("gru").train(prior_sampler(UniversalMixture(5), length=32), steps=3000)
net.fit("0101010").predict_proba()
```

`arch` is `"gru"` or `"transformer"` for sequences and `"mlp"` when only a fixed window matters. On this task the choice made no difference inside the training distribution and none of them survived outside it.

Reproduce the table: `python examples/amortized_solomonoff.py` (a few minutes; results in `examples/amortized_solomonoff_results.json`). Tests: `python -m unittest discover -s tests`.

## What is here

| model | class | source |
|---|---|---|
| Rule of succession | `LaplaceRule` | Laplace; Solomonoff 1964 part II derives it for Bernoulli sequences |
| KT estimator | `KTEstimator` | Krichevsky and Trofimov 1981 |
| Fixed-order Markov model | `MarkovModel` | Solomonoff 1964 part II |
| Mixture with the convergence bound | `BayesMixture`, `squared_error_total` | Solomonoff 1978 |
| Context-tree weighting | `ContextTreeWeighting` | Willems, Shtarkov, Tjalkens 1995. Not Solomonoff's; it is his recipe on a class where the sum can be done |
| Universal machine | `machine.run`, `programs` | a six-instruction Turing-complete language |
| Universal prior, length- and time-bounded | `UniversalMixture` | Solomonoff 1960, 1964 part I |
| Optimal-order program search | `LevinSearch` | Levin 1973; Solomonoff 1984, 1986 |
| Learned stand-in | `neural.NeuralPredictor` | Grau-Moya et al. 2024 |

## What is not here

"Every model in Solomonoff's papers" is not achieved. Missing: the 1956 inductive inference machine; grammar discovery from 1964 part II; induction over unordered sets and over input-output pairs (the other two of his "three kinds of induction"); and the incremental learning systems of 1989 to 2003, in which solved problems change the search order for later ones. `LevinSearch` is the search those systems start from, without the learning.

Limits of what is here: `UniversalMixture` is exact only up to its two cut-offs (program length and steps). Its prior weights sum to about 0.086, because most short strings of instructions are malformed or print nothing. Predictions are ratios, so that does not affect them. `complexity()` is relative to this toy language; another language shifts it by a constant that can be large.
