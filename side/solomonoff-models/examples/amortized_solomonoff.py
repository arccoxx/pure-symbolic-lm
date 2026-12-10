"""Can a trained network stand in for the Solomonoff mixture? A measured answer.

Train three networks on outputs of programs of at most TRAIN instructions,
drawn by prior weight. Then score everything, in bits per 32-bit sequence, on

  A. fresh draws from the same prior (what the network was trained for), and
  B. sequences that only longer programs (TRAIN+1 .. BIG instructions) write,
     which no training program produces.

A fourth network is trained on the longer programs too, to show what that buys.

The exact mixture over programs up to TRAIN is the best possible on A. The
exact mixture up to BIG is the reference on B.

    python examples/amortized_solomonoff.py            # about ten minutes on two cores
"""

import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solomonoff_models import ContextTreeWeighting, KTEstimator, UniversalMixture
from solomonoff_models.neural import NeuralPredictor, prior_sampler

LENGTH, TRAIN, BIG, STEPS, TESTS = 32, 5, 8, 3000, 1000


def main():
    t = time.time(); small = UniversalMixture(TRAIN, 300, LENGTH); t_small = time.time() - t
    t = time.time(); big = UniversalMixture(BIG, 300, LENGTH); t_big = time.time() - t
    print(f"exact mixture: {small.programs} programs up to {TRAIN} instructions writing {len(small.table)} distinct "
          f"outputs ({t_small:.1f}s); {big.programs} up to {BIG} writing {len(big.table)} ({t_big:.1f}s)", flush=True)

    known = {tuple(out[:LENGTH]) for _w, _p, out, _n in small.table if len(out) >= LENGTH}
    a_stream = prior_sampler(small, LENGTH, seed=991)
    test_a = [next(a_stream) for _ in range(TESTS)]
    b_stream = prior_sampler(big, LENGTH, seed=992, keep=lambda out: tuple(out[:LENGTH]) not in known)
    test_b = [next(b_stream) for _ in range(TESTS)]
    novel = len({tuple(s) for s in test_b})
    print(f"test A: {len({tuple(s) for s in test_a})} distinct sequences; test B: {novel} distinct, none seen in training")

    def mean_bits(model, tests):
        cache = {}
        for s in tests:
            if tuple(s) not in cache:
                cache[tuple(s)] = model.bits(s)
        return statistics.fmean(cache[tuple(s)] for s in tests)

    rows = {}
    for name, model in (("coin flip (no model)", None), ("KT estimator", KTEstimator()),
                        ("context-tree weighting, depth 8", ContextTreeWeighting(8)),
                        (f"exact mixture, programs <= {TRAIN}", small), (f"exact mixture, programs <= {BIG}", big)):
        if model is None:
            rows[name] = (float(LENGTH), float(LENGTH))
            continue
        rows[name] = (mean_bits(model, test_a), mean_bits(model, test_b))
        print(f"{name}: A {rows[name][0]:.2f}  B {rows[name][1]:.2f}", flush=True)

    for arch, source, limit in (("mlp", small, TRAIN), ("gru", small, TRAIN), ("transformer", small, TRAIN),
                                ("gru", big, BIG)):
        net = NeuralPredictor(arch, hidden=64, window=16, max_length=LENGTH)
        t = time.time()
        net.train(prior_sampler(source, LENGTH, seed=7), steps=STEPS, log=1000)
        trained = time.time() - t
        a = statistics.fmean(net.batch_bits(test_a))
        b = statistics.fmean(net.batch_bits(test_b))
        rows[f"{arch} trained on programs <= {limit}"] = (a, b)
        print(f"{arch} <= {limit}: A {a:.2f}  B {b:.2f}  (trained in {trained:.0f}s)", flush=True)

    print("\n| model | A: same prior | B: longer programs only |\n|---|---|---|")
    for name, (a, b) in rows.items():
        print(f"| {name} | {a:.2f} | {'inf' if b == float('inf') else f'{b:.2f}'} |")
    out = Path(__file__).with_name("amortized_solomonoff_results.json")
    out.write_text(json.dumps({"length": LENGTH, "train": TRAIN, "big": BIG, "steps": STEPS, "tests": TESTS,
                               "programs_small": small.programs, "programs_big": big.programs,
                               "outputs_small": len(small.table), "outputs_big": len(big.table),
                               "seconds_build_small": t_small, "seconds_build_big": t_big,
                               "rows": {k: list(v) for k, v in rows.items()}}, indent=1))


if __name__ == "__main__":
    main()
