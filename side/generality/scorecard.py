"""A small generality scorecard: one method family, scored on all three pslm tests.

Tests (all frozen, all already in this repository):
    sound    spell a word, get its pronunciation exactly right        benchmarks/g2p_v3_results.jsonl
    order    put a scrambled phrase back in order exactly              benchmarks/order_v*_results.jsonl
    meaning  given a definition, name the word (first guess)           benchmarks/define_v1_results.jsonl

Nothing is rerun. This script reads the recorded results and puts them on one scale:

    skill = (score - chance) / (1 - chance)        0 = guessing, 1 = perfect

and reports two summaries per family: the mean skill, and the weakest skill. A general system
is one whose WEAKEST skill is high; the mean alone hides a method that is good at one thing.

This is the computable form of "intelligence relative to a score": the score is named (the three
tests), and each family is a way of producing answers. It says nothing about tasks outside these three.

Where a setting was tuned, the run chosen on the dev split is used, never the best test number.

    python3 side/generality/scorecard.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
TASKS = ("sound", "order", "meaning")


def rows(name: str) -> list[dict]:
    path = BENCH / name
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pick(records, **want) -> dict:
    """The last record whose fields equal ``want``."""
    found = [r for r in records if all(r.get(k) == v for k, v in want.items())]
    if not found:
        raise LookupError(f"no recorded run with {want}")
    return found[-1]


def gather() -> tuple[dict, dict]:
    sound, define = rows("g2p_v3_results.jsonl"), rows("define_v1_results.jsonl")
    order2, order3, order6 = (rows(f"order_v{k}_results.jsonl") for k in (2, 3, 6))
    order_n = order6[-1]["n"]
    chance = {"sound": 0.0,                                   # guessing a whole pronunciation: effectively never right
              "order": min(r["exact"] for r in rows("order_v1_results.jsonl")),      # the recorded random-order run
              "meaning": define[-1]["chance_top1"]}
    families = {
        "hand-written rules only": {
            "sound": (pick(sound, mode="symbolic")["exact"], "1976 letter-to-sound rules"),
            "order": (None, "no rule set for this was written"),
            "meaning": (None, "no rule set for this was written"),
        },
        "counts, first version": {
            "sound": (pick(sound, mode="aligned_backoff")["exact"], "aligned back-off table"),
            "order": (pick(order2, condition="base")["exact"], "two-word follow table"),
            "meaning": (pick(define, variant="webster only")["top1"], "word overlap, one dictionary"),
        },
        "counts, best recorded": {
            "sound": (pick(sound, mode="joint_transducer")["exact"], "joint letter-sound table"),
            "order": (pick(order6, condition="round-five text + Wiktionary")["exact"], "three-word table, word classes, four references"),
            "meaning": (pick(define, chosen_on_dev=True)["top1"], "word overlap, two dictionaries, tuned on dev"),
        },
        "small neural network": {
            "sound": (pick(sound, mode="mlp")["exact"], "the repository's MLP baseline"),
            "order": (None, "never built"),
            "meaning": (None, "never built"),
        },
    }
    ceiling = {"order: three-word table that has seen the answers":
               pick(order3, condition="ceiling: three-word mixture that has seen the answers")["exact"]}
    return {"chance": chance, "families": families, "ceiling": ceiling, "order_n": order_n}, chance


def skill(score, chance: float) -> float:
    """0 for guessing (or for no model at all), 1 for perfect."""
    if score is None:
        return 0.0
    return max(0.0, (score - chance) / (1.0 - chance))


def scorecard() -> dict:
    data, chance = gather()
    out = {"chance": chance, "families": {}, "ceiling": data["ceiling"]}
    for name, tasks in data["families"].items():
        skills = {t: skill(tasks[t][0], chance[t]) for t in TASKS}
        out["families"][name] = {
            "raw": {t: tasks[t][0] for t in TASKS}, "how": {t: tasks[t][1] for t in TASKS}, "skill": skills,
            "mean_skill": sum(skills.values()) / len(TASKS), "weakest_skill": min(skills.values()),
            "weakest_task": min(TASKS, key=skills.get)}
    return out


def main() -> int:
    card = scorecard()
    c = card["chance"]
    print(f"chance: sound {c['sound']:.3f}, order {c['order']:.3f}, meaning {c['meaning']:.4f}\n")
    print("| method family | sound | order | meaning | mean skill | weakest skill |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, f in card["families"].items():
        cells = [("none" if f["raw"][t] is None else f"{f['raw'][t]:.3f}") for t in TASKS]
        print(f"| {name} | " + " | ".join(cells) + f" | {f['mean_skill']:.3f} | {f['weakest_skill']:.3f} ({f['weakest_task']}) |")
    Path(__file__).with_name("scorecard.json").write_text(json.dumps(card, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
