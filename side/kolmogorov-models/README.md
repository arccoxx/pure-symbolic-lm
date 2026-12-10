# kolmogorov-models

Models from Andrey Kolmogorov's work that can be run, behind plain `fit` / `predict` calls or single functions.

## Report

Kolmogorov's work covers more ground than one library can: probability, turbulence, dynamical systems, logic, complexity. This package takes the parts that are models you can hand data to.

**Complexity.** K(x), the length of the shortest program that prints x, cannot be computed. A compressor gives an upper bound and only an upper bound. Measured here: 15,389 characters of English prose compress to 5,332 bytes; 20,000 random bytes do not compress at all (20,016). The bound is one-sided. The digits of pi do not compress either and have a very short program. A string looking random to a compressor says nothing certain about it.

**Distance without features.** The normalised compression distance between two inputs is 0.08 for a text and itself, 0.79 for two halves of the same document, and 1.04 for text against noise. `NCDClassifier` is nearest-neighbour on that distance and tells English from French sentences from four examples of each, with no tokeniser and no features.

**Choosing a model by description length.** For 4,000 bits from a source whose next bit depends on the last two:

| order | bits for the model | bits for the data | total |
|---:|---:|---:|---:|
| 0 | 6 | 3,996 | 4,002 |
| 1 | 12 | 3,024 | 3,036 |
| **2** | 24 | 2,937 | **2,961** |
| 3 | 48 | 2,933 | 2,981 |
| 4 | 96 | 2,929 | 3,025 |
| 5 | 191 | 2,923 | 3,114 |

Higher orders always fit the data a little better. The total picks order 2, the true one, because past that the model costs more to state than it saves.

**Superposition.** Kolmogorov's 1957 theorem says every continuous function of many variables is a sum of one-variable functions of sums of one-variable functions. No fixed squashing function is needed, only learned curves. `AdditiveModel` (one layer, fitted exactly by least squares) reaches R² above 0.99 on `sin(3a) + b²` and below 0.1 on the product `a × b`. `KolmogorovArnoldRegressor` (two layers) fits the product above 0.9. So the second layer is what buys interaction between inputs. The theorem's own inner functions are too rough to compute with; the practical models keep its shape and use smooth curves.

**In the synthesis frame.** This package shows the same thing `solomonoff-models` does from the other side. The ideal quantity is out of reach; every usable tool is the ideal restricted to something that can be enumerated (a compressor, a list of orders, a family of curves), and its guarantees hold only relative to that restriction.

## Install

    pip install -e side/kolmogorov-models            # standard library only
    pip install -e "side/kolmogorov-models[kan]"     # adds PyTorch for KolmogorovArnoldRegressor

## Use

```python
from kolmogorov_models import complexity, ncd, NCDClassifier, MarkovOrderSelector, PolynomialDegreeSelector
from kolmogorov_models import ks_two_sample, MarkovChain, ProbabilitySpace, AdditiveModel

complexity(b"ab" * 5000)                 # bits, an upper bound
ncd(text_a, text_b)                      # 0 = same, 1 = unrelated

clf = NCDClassifier(k=3).fit(texts, labels)
clf.predict(["some new text"])

MarkovOrderSelector(max_order=6).fit(sequence).order_
PolynomialDegreeSelector(max_degree=8).fit(x, y).degree_

ks_two_sample(sample_a, sample_b)        # {'statistic': ..., 'p_value': ...}

chain = MarkovChain([[0.9, 0.1], [0.5, 0.5]])
chain.n_step(10); chain.stationary(); chain.reversible()

die = ProbabilitySpace({i: 1/6 for i in range(1, 7)})     # refuses weights that break the axioms
die.given(lambda o: o == 6, lambda o: o % 2 == 0)         # 1/3

AdditiveModel(harmonics=6).fit(X, y).score(X_test, y_test)
```

Tests: `python -m unittest discover -s tests`. The K-S statistic is checked against SciPy to 12 places when SciPy is installed.

## What is here

| idea | where | source |
|---|---|---|
| Complexity bound, conditional complexity, randomness deficiency | `complexity.py` | Kolmogorov 1965 |
| Compression distance and classifier | `ncd`, `NCDClassifier` | Cilibrasi and Vitanyi 2005, built on Kolmogorov complexity |
| Two-part codes for model choice | `MarkovOrderSelector`, `PolynomialDegreeSelector` | Kolmogorov 1965 as made practical by Rissanen 1978 |
| Axioms of probability | `ProbabilitySpace` | Kolmogorov 1933 |
| Kolmogorov-Smirnov test and distribution | `ks_one_sample`, `ks_two_sample`, `kolmogorov_sf` | Kolmogorov 1933, Smirnov 1939 |
| Chapman-Kolmogorov equation, reversibility | `MarkovChain` | Kolmogorov 1931, 1936 |
| Turbulence spectrum | `k41_spectrum`, `spectral_slope` | Kolmogorov 1941 |
| Superposition models | `AdditiveModel`, `KolmogorovArnoldRegressor` | Kolmogorov 1957; Arnold 1957 |

## What is not here

Most of Kolmogorov's output: the forward and backward equations in continuous time, KAM theory, Kolmogorov-Sinai entropy, the structure function, the zero-one law, intuitionistic logic, the Kolmogorov-Wiener filter, the Kolmogorov automaton. The asymptotic K-S p-value is used; for samples under about 30 an exact method is better.
