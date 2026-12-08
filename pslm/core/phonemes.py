"""Elovitz / NRL 1976 letter-to-sound rules.

The matcher follows the public Perl port in greg-kennedy/p5-NRL-TextToPhoneme
(NRL-TTP.pl): character classes, left-context anchored at the end of the
prefix, match text literal, first matching rule in group-length order wins.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pslm.core.trace import step

CLASSES = {
    "#": "[AEIOUY]+",
    ".": "[BDVGJLMNRWZ]",
    "%": "(?:ER|E|ES|ED|ING|ELY)",
    "&": "(?:S|C|G|Z|X|J|CH|SH)",
    "@": "(?:T|S|R|D|L|Z|N|J|TH|CH|SH)",
    "^": "[BCDFGHJKLMNPQRSTVWXZ]",
    "+": "[EIY]",
    ":": "[BCDFGHJKLMNPQRSTVWXZ]*",
}
CLASS_RE = re.compile("([#.%&@^+:])")
RULE_RE = re.compile(r"^([#.%&@^+: A-Z']*)\[([^]]+)\]([#.%&@^+: A-Z']*)=(.+)$")


def _subst(text: str) -> str:
    return CLASS_RE.sub(lambda match: CLASSES[match.group(1)], text)


def _phonemes(result: str) -> str:
    body = result[1:] if result.startswith("=") else result
    body = body.strip()
    if body.startswith("/") and body.endswith("/") and len(body) >= 2:
        body = body[1:-1]
    tokens = []
    for token in body.split():
        if not token:
            continue
        if token.startswith("<") and token.endswith(">"):
            continue
        tokens.append(token)
    return " ".join(tokens)


class RuleSet:
    def __init__(self, table: dict):
        compiled = []
        for group in sorted(table.keys(), key=lambda key: (-len(key), key)):
            for index, line in enumerate(table[group]):
                raw = line.strip()
                match = RULE_RE.match(raw)
                if not match:
                    continue
                left, current, right, result = match.groups()
                compiled.append(
                    {
                        "id": f"nrl:{group}:{index}",
                        "raw": raw,
                        "left": re.compile(_subst(left) + r"$"),
                        "right": re.compile("^" + re.escape(current) + _subst(right)),
                        "n": len(current),
                        "phon": _phonemes(result),
                    }
                )
        if len(compiled) < 300:
            raise ValueError(f"expected the NRL table, loaded {len(compiled)} rules")
        self.rules = compiled

    @classmethod
    def load(cls, path: Path) -> "RuleSet":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def normalize(self, text: str) -> str:
        normalized = " " + text.upper() + " "
        normalized = re.sub(r"([^A-Z ]+)", r" \1 ", normalized)
        normalized = re.sub(r"\s+", " ", normalized)
        if not normalized.startswith(" "):
            normalized = " " + normalized
        if not normalized.endswith(" "):
            normalized = normalized + " "
        return normalized

    def matching(self, normalized: str, index: int, limit: int = 4) -> list[dict]:
        prefix = normalized[:index]
        rest = normalized[index:]
        found = []
        for rule in self.rules:
            if rule["left"].search(prefix) and rule["right"].search(rest):
                found.append(rule)
                if len(found) >= limit:
                    break
        return found

    def _greedy(self, normalized: str, force: tuple[int, int] | None = None) -> tuple[str, str, list[dict]]:
        index = 1
        pieces: list[str] = []
        traces: list[dict] = []
        missed = False
        branched = False
        while index < len(normalized):
            if normalized[index] == " ":
                index += 1
                continue
            matches = self.matching(normalized, index)
            if not matches:
                missed = True
                traces.append(step("phoneme", "nrl:no-rule", normalized[index]))
                index += 1
                continue
            chosen = matches[0]
            if force is not None and not branched and index == force[0] and force[1] < len(matches):
                chosen = matches[force[1]]
                branched = True
            if chosen["phon"]:
                pieces.append(chosen["phon"])
            traces.append(step("phoneme", chosen["id"], chosen["raw"]))
            index += chosen["n"]
        output = " ".join(pieces).strip()
        status = "unknown" if missed or not output else "ok"
        if not output:
            output = "unknown"
        return output, status, traces

    def translate(self, text: str) -> tuple[str, str, list[dict]]:
        return self._greedy(self.normalize(text))

    def candidates(self, text: str, limit: int = 4) -> list[str]:
        """Primary pronunciation first, then branches at the first ambiguity.

        The primary string is still the deterministic first-match result.
        Later candidates exist so a ranker can prefer a different legal rule
        path. No candidate is invented outside the rule table.
        """
        normalized = self.normalize(text)
        primary, _status, _traces = self._greedy(normalized)
        found = [primary]
        branch_at = None
        index = 1
        while index < len(normalized):
            if normalized[index] == " ":
                index += 1
                continue
            matches = self.matching(normalized, index)
            if len(matches) > 1:
                branch_at = index
                break
            if not matches:
                index += 1
                continue
            index += matches[0]["n"]
        if branch_at is None:
            return found
        matches = self.matching(normalized, branch_at)
        for choice in range(1, min(len(matches), limit)):
            alt, _status, _traces = self._greedy(normalized, force=(branch_at, choice))
            if alt not in found:
                found.append(alt)
            if len(found) >= limit:
                break
        return found
