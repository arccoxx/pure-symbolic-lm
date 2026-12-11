"""ai_origins: the four side libraries as one.

    import ai_origins as ao

    ao.solomonoff.ContextTreeWeighting(8).fit("011011011").predict_proba()
    ao.shannon.entropy("hello world")
    ao.kolmogorov.ncd(a, b)
    ao.dartmouth.prove("(p -> q) -> (~q -> ~p)")

    ao.find("entropy")          # search every model by word
    ao.by_person("Shannon")     # everything from one person
    ao.get("Pandemonium")       # the object itself
    ao.catalogue()              # the full list

The four libraries stay separate packages; this one only gathers them. From a
source checkout it works without installing anything.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_PARTS = {"solomonoff": "solomonoff_models", "kolmogorov": "kolmogorov_models",
          "shannon": "shannon_models", "dartmouth": "dartmouth_models"}


def _load(short: str, package: str):
    try:
        return importlib.import_module(package)
    except ModuleNotFoundError as error:
        if error.name != package:
            raise
        folder = Path(__file__).resolve().parent.parent / f"{short}-models"       # source checkout
        if not (folder / package).is_dir():
            raise
        sys.path.insert(0, str(folder))
        return importlib.import_module(package)


solomonoff = _load("solomonoff", "solomonoff_models")
kolmogorov = _load("kolmogorov", "kolmogorov_models")
shannon = _load("shannon", "shannon_models")
dartmouth = _load("dartmouth", "dartmouth_models")

__version__ = "0.1.0"

# (name, library, person, year, kind, one line)
_ROWS = [
    ("LaplaceRule", "solomonoff", "Laplace / Solomonoff", 1964, "predictor", "rule of succession for a binary sequence"),
    ("KTEstimator", "solomonoff", "Krichevsky, Trofimov", 1981, "predictor", "the add-one-half estimator"),
    ("MarkovModel", "solomonoff", "Solomonoff", 1964, "predictor", "fixed-order Markov model of bits"),
    ("BayesMixture", "solomonoff", "Solomonoff", 1978, "predictor", "mixture of models with the convergence bound"),
    ("ContextTreeWeighting", "solomonoff", "Willems, Shtarkov, Tjalkens", 1995, "predictor", "exact mixture over every tree model"),
    ("UniversalMixture", "solomonoff", "Solomonoff", 1960, "predictor", "the universal prior with length and time cut-offs"),
    ("LevinSearch", "solomonoff", "Levin / Solomonoff", 1973, "search", "find a short program that prints a sequence"),
    ("run", "solomonoff", "Solomonoff", 1964, "machine", "the small universal machine the programs run on"),
    ("complexity", "kolmogorov", "Kolmogorov", 1965, "measure", "upper bound on description length by compression"),
    ("conditional_complexity", "kolmogorov", "Kolmogorov", 1965, "measure", "extra bits for x once y is known"),
    ("randomness_deficiency", "kolmogorov", "Kolmogorov", 1965, "measure", "bits by which data compresses"),
    ("ncd", "kolmogorov", "Cilibrasi, Vitanyi", 2005, "measure", "normalised compression distance"),
    ("NCDClassifier", "kolmogorov", "Cilibrasi, Vitanyi", 2005, "classifier", "nearest neighbours under compression distance"),
    ("MarkovOrderSelector", "kolmogorov", "Kolmogorov / Rissanen", 1978, "model choice", "Markov order by description length"),
    ("PolynomialDegreeSelector", "kolmogorov", "Kolmogorov / Rissanen", 1978, "model choice", "polynomial degree by description length"),
    ("ProbabilitySpace", "kolmogorov", "Kolmogorov", 1933, "probability", "finite space that enforces the axioms"),
    ("ks_one_sample", "kolmogorov", "Kolmogorov", 1933, "test", "sample against a distribution"),
    ("ks_two_sample", "kolmogorov", "Kolmogorov, Smirnov", 1939, "test", "two samples against each other"),
    ("MarkovChain", "kolmogorov", "Kolmogorov", 1931, "probability", "Chapman-Kolmogorov, stationary distribution, reversibility"),
    ("k41_spectrum", "kolmogorov", "Kolmogorov", 1941, "physics", "turbulence energy spectrum"),
    ("AdditiveModel", "kolmogorov", "Kolmogorov", 1957, "regressor", "sum of learned one-variable curves, closed form"),
    ("KolmogorovArnoldRegressor", "kolmogorov", "Kolmogorov, Arnold", 1957, "regressor", "two-layer superposition model (needs PyTorch)"),
    ("entropy", "shannon", "Shannon", 1948, "measure", "entropy in bits from samples or a distribution"),
    ("mutual_information", "shannon", "Shannon", 1948, "measure", "information two variables share"),
    ("conditional_entropy", "shannon", "Shannon", 1948, "measure", "uncertainty left in X once Y is known"),
    ("kl_divergence", "shannon", "Kullback, Leibler", 1951, "measure", "divergence between two distributions"),
    ("NGramSource", "shannon", "Shannon", 1948, "language model", "approximations to English, letters or words"),
    ("guessing_entropy_bounds", "shannon", "Shannon", 1951, "measure", "entropy of text from a guessing game"),
    ("shannon_code", "shannon", "Shannon", 1948, "code", "code with lengths ceil(-log2 p)"),
    ("shannon_fano_code", "shannon", "Shannon, Fano", 1949, "code", "top-down splitting code"),
    ("huffman_code", "shannon", "Huffman", 1952, "code", "the optimal prefix code"),
    ("capacity", "shannon", "Shannon / Blahut, Arimoto", 1948, "channel", "capacity of any discrete channel"),
    ("awgn_capacity", "shannon", "Shannon", 1949, "channel", "capacity of a band-limited noisy channel"),
    ("Hamming74", "shannon", "Hamming", 1950, "code", "four bits in seven, one error corrected"),
    ("sinc_reconstruct", "shannon", "Shannon", 1949, "signal", "the sampling theorem"),
    ("one_time_pad", "shannon", "Shannon", 1949, "secrecy", "the perfectly secret cipher"),
    ("unicity_distance", "shannon", "Shannon", 1949, "secrecy", "ciphertext needed to pin down a key"),
    ("series", "shannon", "Shannon", 1937, "circuit", "relay contacts in series (and parallel, switch, equivalent)"),
    ("MindReader", "shannon", "Shannon, Hagelbarger", 1953, "predictor", "the penny-matching machine"),
    ("Theseus", "shannon", "Shannon", 1950, "learner", "the maze-solving mouse"),
    ("minimax", "shannon", "Shannon", 1950, "search", "depth-limited game-tree search"),
    ("lisp", "dartmouth", "McCarthy", 1960, "language", "a Lisp evaluator"),
    ("GPS", "dartmouth", "Newell, Simon", 1957, "search", "means-ends analysis"),
    ("prove", "dartmouth", "More", 1957, "prover", "complete propositional prover with readable proofs"),
    ("SelfPlayLearner", "dartmouth", "Samuel", 1959, "learner", "learns a game by playing itself"),
    ("Pandemonium", "dartmouth", "Selfridge", 1959, "classifier", "feature demons and cognitive demons"),
    ("threshold_unit", "dartmouth", "McCulloch, Pitts", 1943, "neuron", "the threshold-logic unit"),
    ("Perceptron", "dartmouth", "Rosenblatt / Minsky, Papert", 1969, "classifier", "one layer; learns AND and OR, never XOR"),
    ("HebbianMemory", "dartmouth", "Hebb / Rochester", 1956, "memory", "recalls stored patterns from damaged copies"),
    ("MazeReinforcer", "dartmouth", "Minsky", 1951, "learner", "rewarded choices become more likely"),
    ("Homeostat", "dartmouth", "Ashby", 1948, "adaptive system", "finds stability by blind rewiring"),
    ("genetic_search", "dartmouth", "Holland", 1975, "search", "the genetic algorithm"),
]

_LIBRARIES = {"solomonoff": solomonoff, "kolmogorov": kolmogorov, "shannon": shannon, "dartmouth": dartmouth}


def catalogue() -> list[dict]:
    """Every model: name, library, person, year, kind, summary and how to import it."""
    return [{"name": name, "library": library, "person": person, "year": year, "kind": kind, "summary": summary,
             "use": f"ai_origins.{library}.{name}"} for name, library, person, year, kind, summary in _ROWS]


def get(name: str):
    """The class or function with this name, from whichever library has it."""
    matches = [row for row in _ROWS if row[0].lower() == name.lower()]
    if not matches:
        raise KeyError(f"no model named {name!r}; try ai_origins.find({name!r})")
    return getattr(_LIBRARIES[matches[0][1]], matches[0][0])


def find(text: str) -> list[dict]:
    """Entries whose name, person, kind or summary contains ``text`` (case ignored)."""
    needle = text.lower()
    return [row for row in catalogue()
            if any(needle in str(row[key]).lower() for key in ("name", "person", "kind", "summary"))]


def by_person(person: str) -> list[dict]:
    needle = person.lower()
    return [row for row in catalogue() if needle in row["person"].lower()]


def table() -> str:
    """The catalogue as a Markdown table."""
    lines = ["| model | person | year | kind | what it is | use |", "|---|---|---:|---|---|---|"]
    for row in sorted(catalogue(), key=lambda r: (r["year"], r["name"])):
        lines.append(f"| {row['name']} | {row['person']} | {row['year']} | {row['kind']} | {row['summary']} | `{row['use']}` |")
    return "\n".join(lines)


__all__ = ["by_person", "catalogue", "dartmouth", "find", "get", "kolmogorov", "shannon", "solomonoff", "table"]
