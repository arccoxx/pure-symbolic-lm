# Field generator

A field is a continuous function equipped with a constructive modulus of continuity, in the sense of Type-2 computable analysis. The evaluator returns a rational. The modulus is an object the tests can check. Binary floats are not used on this path.

## Definition

A field carries four pieces.

1. A domain. Either a closed box in `Q^n`, or a finite discrete set with the discrete metric (distance 0 or 1).
2. A sampling grid with a declared positive spacing. On a discrete domain the spacing is 1.
3. A modulus witness `mu`. For an output precision `n`, `mu(n)` is an input precision. The witness is either an explicit Lipschitz constant in the `L^∞` metric, a finite table (discrete domains), or a modulus derived from those by the algebra below.
4. `eval(q, n)`, a rational. Whenever `q` is within `2^{-mu(n)}` of a domain point `x`, `|eval(q, n) - f(x)| <= 2^{-n}`.

The implementation maintains a stronger pairwise form that the property tests check directly, because `f(x)` is not always a rational. If `||q - r|| <= 2^{-mu(n)}`, then `|eval(q, n) - eval(r, n)| <= 2^{-n}`. For a Lipschitz constant `L`, `mu(n) = n + 2 + ceil(log2(L))` when `L > 0`, and `mu(n) = 0` when `L = 0`. The extra two bits leave `2^{-(n+2)}` for the variation of `f` and `2^{-(n+2)}` at each endpoint for the enclosure, and `3 * 2^{-(n+2)} <= 2^{-n}`.

On a discrete domain `mu(n) = 1` for every `n`. Distance at most `1/2` means the query is the table point, and `eval` returns the table value exactly.

`eval` returns `fractions.Fraction`. Enclosures used to build that rational are pairs of rationals. An integer-scaled (dyadic) representation would also meet the signature; this package uses `Fraction` so the bound is exact rather than rounded.

## Python signature

```python
class Field:
    domain: Box | DiscreteDomain
    grid: Grid
    modulus: Modulus          # mu(n: int) -> int, checkable
    range: tuple[Fraction, Fraction]
    continuity: str           # "lipschitz" or "discrete"
    exact: bool

    def mu(self, n: int) -> int: ...
    def eval(self, q, n: int) -> Fraction: ...
```

`q` is a rational coordinate tuple on a box, or a point of the discrete domain. `n` is the output precision.

## Haskell signature

The one-dimensional case, as a type and not as a claim that this repository is written in Haskell:

```haskell
newtype CReal = CReal (Int -> Rational); data Field = Field {modulus :: Int -> Int, eval :: Int -> Rational -> Rational}
```

```haskell
newtype CReal = CReal (Int -> Rational)
data Field = Field {modulus :: Int -> Int, eval :: Int -> Rational -> Rational}
```

The Python field is the `n`-dimensional and discrete-domain version of that pair. `CReal` is the usual fast-Cauchy name of a real: precision in, rational approximation out.

## Algebra

Pointwise sum, scale, and product derive a modulus instead of recomputing a derivative.

| operation | evaluator | modulus |
| --- | --- | --- |
| `f + g` | `eval_f(q, n+1) + eval_g(q, n+1)` | `max(mu_f(n+1), mu_g(n+1))` |
| `c * f` | `c * eval_f(q, n + ceil(log2(|c|)))` | `mu_f` shifted by that same integer. `c = 0` is the zero field, `mu = 0` |
| `f * g` | each factor read at `n + ceil(log2(B_f + B_g))` | the max of those two shifted moduli. `B` bounds `|eval|` |
| `f ∘ g` | `eval_f(clamp(eval_g(q, mu_f(n))), n)` | `mu_g(mu_f(n))` |
| curry | fixed coordinates are exact rationals inside the box | the original modulus. Fixed axes contribute distance 0 |
| independent sum | `f(x) + g(y)` on the product of the boxes | `max(mu_f(n+1), mu_g(n+1))` |

Projection of a point onto a box is non-expansive in `L^∞`, so the clamp in composition does not increase the distance between two inner approximations. A discrete field is not composed into a real interval. That would be a continuous extension this package does not have.

## Field to symbol

Argmax and threshold are not continuous. `decide` and `decide_intervals` return a `Decision` with `continuous = False` and a trace whose steps use layer `field` and ids `discontinuous:argmax` and `discontinuous:threshold`.

Scores are exact rationals or rational enclosures. The error bound is `2^{-precision}`. A lone symbol is selected. Two symbols whose certified margin is at most the error bound — including a tie, where the margin is `<= 0` — return the symbol `unknown`. The trace lists every score.

Rule tables are fields on the finite set of rule ids. `nrl_rule_field` maps each NRL rule id to its index in match order. `first_span_decision` scores the rules that match the first consumable span by the negative of that index and runs `decide`. Distinct indices differ by at least 1, so with error bound `2^{-4} < 1` the decision is the same rule the existing first-match walk returns. An empty match list is `unknown`.

## Seeds

### Reservoir readout

The integer reservoir's codes are a finite set. `readout_score_field` is the pre-argmax score on that set: 1 on contexts whose table stores the named symbol, 0 otherwise. It is continuous in the discrete metric. `field_generate` follows `ReadoutModel.generate` and takes the next symbol from `decide`. A stored symbol has score 1 against an abstain score of 0, so the margin is 1, which clears `2^{-8}`. A missing row is an empty score list and returns `unknown`, which is the readout's abstention. Stop tokens `$` and `|` are unchanged. Output strings match the existing readout. That match is a test, and the held-out benchmark checks it again on the fitted model.

The sign of a code bit, read as a function of a real relaxation of the linear form, jumps from `-1` to `1` at 0. `refuse_reservoir_code_extension` raises `NotContinuous`. No Lipschitz constant is stored for that extension.

### Heat kernel

`pslm.neural.continuum` uses bandwidth `0.35` and a 16-point trapezoid grid on `[-1, 1]`. Those decimals are the rationals `7/20` and spacing `2/15`. The field is

```text
K(x, y) = exp(-(x - y)^2 / (4 * beta)) / sqrt(4 * pi * beta)
```

on the box `[-1, 1]^2`. For `u, v >= 0`, `|exp(-u) - exp(-v)| <= |u - v|` because `1 - exp(-t) <= t`. On this box that yields the Lipschitz constant `(40/7) / sqrt(4 * pi * beta)`, stored as a rational upper bound from a Machin enclosure of `pi` and a certified square root. `mu` is the Lipschitz modulus of that constant.

The quadrature score of one fixed string is a constant field (Lipschitz 0). Its value is the midpoint of a rational enclosure of the same weighted kernel the float code approximates with `math.exp`. The float code is not the certificate.

### Time-neuron wave

`exp(-a * lag) * sin(w * lag)` for `lag > 0`, and 0 for `lag <= 0`, summed over the repo's frequencies `(1, 2, 3, 5)` and decays `3/20, 1/5, 1/4, 3/10` (the decimal literals `0.15, 0.2, 0.25, 0.3`). Each term's derivative is bounded by `a + w`, including across the kink at a spike, where the value is 0 on both sides. The field is that sum on `[0, 32]`.

Peak counting uses the predicate `previous < value >= next`. That predicate jumps by 1 between the rationals `1/100` and `-1/100` in the middle sample of `(-1, t, 0)`. The same construction with a smaller gap shows that no finite Lipschitz constant works. `refuse_peak_count` raises `NotContinuous` and carries that witness. The wave is the continuous field. The peak count is not.

### Hyperfields

`hyperfield_coordinate_field` is the bipolar vector of `pslm.neural.hyperfields._atom` on the index set `{0, ..., 63}`. The coordinates are the integers `±1` from the FNV-1a and LCG steps, not the floats `±1.0`. The field is discrete and exact.

`refuse_hyperfield_extension` raises `NotContinuous`. The atom is a hash of a token string. It is not a function of a real variable, and this package does not invent a step-function extension in order to attach a modulus.

## Benchmark modes

All three modes score held-out v2, the same set as the symbolic row 0.852 exact / 0.950 partial.

| mode | what it emits |
| --- | --- |
| `field_reservoir` | the readout field. Strings are checked against `ReadoutModel.answer` |
| `field_continuum` | the symbolic string when status is not `ok` or there is a single candidate; otherwise the argmax of heat-kernel score enclosures, or `unknown` if the certified margin is at most `2^{-8}` |
| `field_gated` | the symbolic string only when that same decision selects it; otherwise `unknown` |

The gate precision `8` is fixed in `pslm/field/benchmode.py`. It was not chosen by looking at held-out accuracy. A single legal candidate has no rival, so the symbolic string stands. The benchmark row records how many items had two or more candidates, how many abstained, and how many switched, plus the modulus-check pass count from a fixed-seed probe.

## Established results

These are theorems of the literature. They are not measurements of this repository.

Established result: a computable function from the reals to the reals is continuous. In Type-2 effectivity a name of a real is a fast Cauchy sequence of rationals, and a computable function has a computable modulus of continuity. See Weihrauch, *Computable Analysis*, and the classical observation that a function computed from rational approximations cannot jump.

Established result: the Matiyasevich–Robinson–Davis–Putnam theorem. A set of integers is recursively enumerable if and only if it is Diophantine. Hilbert's tenth problem over `Z` is undecidable.

Established result: the Tarski–Seidenberg theorem. The first-order theory of the real numbers is decidable, and the projection of a semialgebraic set is semialgebraic. The contrast with MRDP is the ring: existential sentences over `Z` are undecidable, and the first-order theory over `R` is decidable.

Nothing in this package decides an arbitrary sentence over `Z`, and the refused maps above are examples, not a completeness claim about which kernels could be given a modulus by a different proof.
