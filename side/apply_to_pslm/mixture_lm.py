"""Side experiment: a Solomonoff-style mixture over the next-word models already in pslm.

Nothing in pslm/ is changed. This script builds the same order-4 table as
pslm.bench.lm_v1, reads thirteen predictors out of it (history of 0..3 words,
caution 1/2/4/8), and combines them three ways on the same held-out text:

- best single: the one lm_v1 chose on its dev split (3 words of history, caution 4);
- Bayes mixture: every predictor weighted by how well it has predicted the
  held-out text so far. No dev split is used. Guarantee: at most log2(13) =
  3.7 bits worse, over the whole text, than whichever predictor turns out best;
- switching mixture (fixed share, Herbster and Warmuth 1998): the same, but a
  fraction ``alpha`` of the weight is re-spread at every word, so the mixture
  can follow a different predictor in different places. ``alpha`` is chosen
  on the dev split.

The mixtures read each held-out word only after predicting it.

    python3 side/apply_to_pslm/mixture_lm.py [--append]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pslm.bench.lm_v1 import gather  # noqa: E402
from pslm.lm import WordModel  # noqa: E402
from pslm.lm.ngram import _PACK, BOS, EOS  # noqa: E402
from pslm.refs import References  # noqa: E402

ORDER = 4
CAUTIONS = (1.0, 2.0, 4.0, 8.0)
EXPERTS = [(1, 1.0)] + [(order, c) for order in (2, 3, 4) for c in CAUTIONS]
ALPHAS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5)     # 0.2 upward added after the first run chose the edge, 0.1
CHOSEN = (4, 4.0)


def expert_probs(model: WordModel, history, word: int) -> list[float]:
    """P(word | history) under every expert, from one walk through the table."""
    base = 1.0 / (len(model.words) - 1)
    value = {c: base for c in CAUTIONS}
    by_k = []
    limit = min(model.order - 1, len(history))
    alive = True
    for k in range(limit + 1):
        if alive:
            key = model._key(history, k)
            entry = model.context[k].get(key)
            if entry is None:
                alive = False
            else:
                total, distinct = divmod(entry, _PACK)
                hits = model.count[k].get(key * model._base + word, 0)
                for c in CAUTIONS:
                    weight = distinct * c if k else distinct
                    value[c] = (hits + weight * value[c]) / (total + weight)
        by_k.append(dict(value))
    while len(by_k) < model.order:
        by_k.append(dict(value))
    return [by_k[order - 1][c] for order, c in EXPERTS]


def stream(model: WordModel, sentences):
    """Yield the list of expert probabilities for every word of every sentence, in order."""
    for words in sentences:
        history = [BOS] * (model.order - 1)
        for word in model.ids(words) + [EOS]:
            yield expert_probs(model, history, word)
            history.append(word)


def score(rows, alpha: float | None):
    """Total bits for: each expert alone, and the mixture (alpha None = plain Bayes, else fixed share)."""
    n = len(EXPERTS)
    weights = [1.0 / n] * n
    single = [0.0] * n
    mixture = 0.0
    for probs in rows:
        p = sum(w * q for w, q in zip(weights, probs))
        mixture -= math.log2(p)
        for i, q in enumerate(probs):
            single[i] -= math.log2(q)
        weights = [w * q / p for w, q in zip(weights, probs)]
        if alpha:
            weights = [(1 - alpha) * w + alpha / n for w in weights]
    return single, mixture, weights


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)
    refs = References()
    train, held_examples, held_definitions, _dropped, dev_examples = gather(refs)
    if refs.missing:
        raise SystemExit(f"missing reference files {refs.missing}; run scripts/fetch_refs.py first")
    model = WordModel(ORDER)
    model.fit(train)
    del train
    chosen = EXPERTS.index(CHOSEN)

    dev_rows = list(stream(model, dev_examples))
    dev = {alpha: score(dev_rows, alpha)[1] / len(dev_rows) for alpha in ALPHAS}
    alpha = min(dev, key=dev.get)
    print("dev bits/word by alpha:", {a: round(b, 4) for a, b in dev.items()}, "-> alpha", alpha)

    report = {"experts": [list(e) for e in EXPERTS], "alpha_grid_dev": {str(a): b for a, b in dev.items()},
              "alpha": alpha, "sets": {}}
    print("\n| held-out set | words | best single on dev (3 words, caution 4) | best single in hindsight | Bayes mixture | switching mixture |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, sentences in (("examples", held_examples), ("definitions", held_definitions)):
        rows = list(stream(model, sentences))
        single, bayes, weights = score(rows, None)
        _s, switching, _w = score(rows, alpha)
        n = len(rows)
        hindsight = min(range(len(EXPERTS)), key=lambda i: single[i])
        report["sets"][name] = {
            "words": n, "chosen_single_bits_per_word": single[chosen] / n,
            "hindsight_single": list(EXPERTS[hindsight]), "hindsight_single_bits_per_word": single[hindsight] / n,
            "bayes_mixture_bits_per_word": bayes / n, "switching_mixture_bits_per_word": switching / n,
            "bayes_regret_bits_total": bayes - single[hindsight], "bound_bits_total": math.log2(len(EXPERTS)),
            "final_bayes_weights": {f"{o}/{c:g}": round(w, 4) for (o, c), w in zip(EXPERTS, weights) if w > 0.001}}
        print(f"| {name} | {n} | {single[chosen] / n:.3f} | {single[hindsight] / n:.3f} (history {EXPERTS[hindsight][0] - 1}, "
              f"caution {EXPERTS[hindsight][1]:g}) | {bayes / n:.3f} | {switching / n:.3f} |")
        assert bayes - single[hindsight] <= math.log2(len(EXPERTS)) + 1e-6, "the mixture bound must hold"
    if args.append:
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = "unknown"
        report.update({"commit": commit, "bench": "side_mixture_lm", "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        with (ROOT / "side" / "apply_to_pslm" / "mixture_lm_results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
