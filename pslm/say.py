"""Pronounce a word and show the rule behind every sound.

    python3 -m pslm.say phone through unhappiness
    python3 -m pslm.say --json cat

This runs the frozen symbolic core only (the 1976 NRL letter-to-sound rules).
It is right on about 30% of dictionary words (docs/G2P_V3.md), and the point
of the command is that you can see which rule produced each sound, including
the wrong ones.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

# A rule reads LEFT[LETTERS]RIGHT=/SOUNDS/. LEFT and RIGHT are context patterns and may be empty.
_RULE = re.compile(r"^(.*)\[(.+)\](.*)=\s*/(.*)/\s*$")


def explain(engine, word: str) -> dict:
    """One word: its pronunciation, the rules that fired, and the alternatives."""
    answer = engine.answer("spelling-to-sound", word)
    steps = []
    for item in answer["trace"]:
        if item["layer"] != "phoneme" or not item["id"].startswith("nrl:"):
            continue
        match = _RULE.match(item["detail"])
        if match:
            letters, sounds = match.group(2).lower(), match.group(4).strip()
        else:
            letters, sounds = "?", item["detail"].strip()
        steps.append({"letters": letters, "rule": item["id"], "sounds": sounds, "text": item["detail"].strip()})
    readings = [item["detail"] for item in answer["trace"] if item["id"].startswith("ambig:")]
    others = [c for c in answer.get("candidates", []) if c not in (answer["output"], "unknown")]
    return {
        "word": word,
        "output": answer["output"],
        "status": answer["status"],
        "steps": steps,
        "listed_readings": readings,
        "other_rule_readings": [] if readings else others,
    }


def render(info: dict) -> str:
    lines = []
    if info["listed_readings"]:
        lines.append(f"{info['word']}  ->  unknown")
        lines.append("  This spelling has more than one listed pronunciation, so the core does not choose:")
        for reading in info["listed_readings"]:
            lines.append(f"    {reading}")
        return "\n".join(lines)
    lines.append(f"{info['word']}  ->  {info['output']}")
    if not info["steps"]:
        lines.append("  No rule fired.")
    width_letters = max((len(step["letters"]) for step in info["steps"]), default=1)
    width_sounds = max((len(step["sounds"]) or len("(silent)") for step in info["steps"]), default=1)
    for step in info["steps"]:
        sounds = step["sounds"] or "(silent)"
        lines.append(
            f"  {step['letters']:<{width_letters}}  ->  {sounds:<{width_sounds}}   {step['rule']:<10} {step['text']}"
        )
    if info["other_rule_readings"]:
        lines.append("  Other readings the rules allow: " + " | ".join(info["other_rule_readings"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pslm-say", description=__doc__.split("\n")[0])
    parser.add_argument("words", nargs="+", help="one or more words")
    parser.add_argument("--json", action="store_true", help="print one JSON object per word")
    args = parser.parse_args(argv)
    from pslm.core.engine import Engine

    engine = Engine()
    blocks = []
    for word in args.words:
        info = explain(engine, word)
        blocks.append(json.dumps(info, sort_keys=True) if args.json else render(info))
    sys.stdout.write(("\n" if args.json else "\n\n").join(blocks) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
