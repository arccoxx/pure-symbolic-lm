"""Chomsky recognizers loaded from ``data/math/grammars``.

A single finite string is trivially regular, so a tier is not a claim about
the language a linguist would assign. It is the lowest tier among the loaded
recognizers that accept that string. Recursively enumerable membership is
only semi-decidable: a Turing machine that does not accept inside its step
budget returns unknown and is never reported as a reject.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

TIER_RANK = {
    "regular": 0,
    "context-free": 1,
    "context-sensitive": 2,
    "recursively-enumerable": 3,
}
NOTE = (
    "A single finite string is trivially regular, so this tier is relative to "
    "the loaded grammar library. RE membership is only semi-decidable."
)


def math_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "math"


class Grammar:
    def __init__(self, payload: dict, lexicon: dict[str, str]):
        self.id = payload["id"]
        self.tier = payload["tier"]
        self.kind = payload["kind"]
        self.input_mode = payload.get("input", "chars")
        self.payload = payload
        self.lexicon = lexicon

    def symbols(self, text: str) -> list[str]:
        if self.input_mode == "pos":
            return [self.lexicon.get(word, "UNK") for word in text.casefold().split()]
        return list(text)

    def accepts(self, text: str, step_budget: int | None = None) -> str:
        symbols = self.symbols(text)
        if self.kind == "dfa":
            return _dfa(self.payload, symbols)
        if self.kind == "cfg":
            return _cyk(self.payload, symbols)
        if self.kind == "csg":
            return _csg(self.payload, symbols, step_budget)
        if self.kind == "tm":
            return _tm(self.payload, symbols, step_budget)
        return "unknown"


class Library:
    def __init__(self, grammars: list[Grammar]):
        self._by_id = {grammar.id: grammar for grammar in grammars}

    def recognizers(self) -> list[Grammar]:
        return [self._by_id[key] for key in sorted(self._by_id)]

    def get(self, grammar_id: str) -> Grammar:
        return self._by_id[grammar_id]

    @classmethod
    def load(cls, root: Path | None = None) -> Library:
        base = Path(root) if root else math_root()
        lexicon = json.loads((base / "pos_lexicon.json").read_text(encoding="utf-8"))
        grammars = []
        for path in sorted((base / "grammars").glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            grammars.append(Grammar(payload, lexicon))
        return cls(grammars)


def _dfa(payload: dict, symbols: list[str]) -> str:
    state = payload["start"]
    transitions = payload["transitions"]
    for symbol in symbols:
        state = transitions.get(state, {}).get(symbol)
        if state is None:
            return "reject"
    return "accept" if state in set(payload["accept"]) else "reject"


def _cyk(payload: dict, symbols: list[str]) -> str:
    if not symbols:
        return "accept" if payload.get("nullable") else "reject"
    terminal: dict[str, set[str]] = {}
    binary: list[tuple[str, str, str]] = []
    for prod in payload["productions"]:
        if len(prod) == 2:
            terminal.setdefault(prod[1], set()).add(prod[0])
        elif len(prod) == 3:
            binary.append((prod[0], prod[1], prod[2]))
    count = len(symbols)
    table = [[set() for _ in range(count + 1)] for _ in range(count)]
    for index, symbol in enumerate(symbols):
        table[index][1] = set(terminal.get(symbol, ()))
    for length in range(2, count + 1):
        for start in range(0, count - length + 1):
            cell = table[start][length]
            for split in range(1, length):
                left = table[start][split]
                right = table[start + split][length - split]
                if not left or not right:
                    continue
                for head, first, second in binary:
                    if first in left and second in right:
                        cell.add(head)
    return "accept" if payload["start"] in table[0][count] else "reject"


def _csg(payload: dict, symbols: list[str], step_budget: int | None) -> str:
    target = tuple(symbols)
    start = (payload.get("start", "S"),)
    budget = payload.get("step_budget", 100000) if step_budget is None else step_budget
    max_len = max(len(target), 1)
    queue = deque([start])
    seen = {start}
    steps = 0
    productions = [(tuple(item["lhs"]), tuple(item["rhs"])) for item in payload["productions"]]
    while queue:
        if steps >= budget or len(seen) > 50000:
            return "unknown"
        steps += 1
        form = queue.popleft()
        if form == target:
            return "accept"
        if len(form) > max_len:
            continue
        for lhs, rhs in productions:
            width = len(lhs)
            if width == 0 or len(form) < width:
                continue
            for index in range(len(form) - width + 1):
                if form[index : index + width] != lhs:
                    continue
                nxt = form[:index] + rhs + form[index + width :]
                if len(nxt) > max_len or nxt in seen:
                    continue
                seen.add(nxt)
                queue.append(nxt)
    return "reject"


def _tm(payload: dict, symbols: list[str], step_budget: int | None) -> str:
    blank = payload.get("blank", "_")
    tape = list(symbols) if symbols else [blank]
    head = 0
    state = payload["start"]
    budget = payload.get("step_budget", 10000) if step_budget is None else step_budget
    accept = set(payload.get("accept") or [])
    reject = set(payload.get("reject") or [])
    missing = payload.get("missing", "unknown")
    transitions = payload["transitions"]
    for _ in range(max(0, budget)):
        if state in accept:
            return "accept"
        if state in reject:
            return "reject"
        if head >= len(tape):
            tape.append(blank)
        if head < 0:
            head = 0
        symbol = tape[head]
        trans = transitions.get(state, {}).get(symbol)
        if trans is None:
            if missing == "reject" and reject:
                return "reject"
            return "unknown"
        new_state, write, move = trans
        tape[head] = write
        if move == "R":
            head += 1
        elif move == "L":
            head = max(0, head - 1)
        state = new_state
    if state in accept:
        return "accept"
    if state in reject:
        return "reject"
    return "unknown"


def classify(text: str, library: Library | None = None, step_budget: int | None = None) -> dict:
    loaded = library or Library.load()
    best: Grammar | None = None
    for grammar in loaded.recognizers():
        if grammar.accepts(text, step_budget=step_budget) != "accept":
            continue
        if best is None or TIER_RANK[grammar.tier] < TIER_RANK[best.tier]:
            best = grammar
        elif TIER_RANK[grammar.tier] == TIER_RANK[best.tier] and grammar.id < best.id:
            best = grammar
    if best is None:
        return {"grammar": None, "note": NOTE, "relative_to_library": True, "tier": "unknown"}
    return {
        "grammar": best.id,
        "note": NOTE,
        "relative_to_library": True,
        "tier": best.tier,
    }


def annotate(result: dict) -> dict:
    """Copy a core result and append the library-relative tier to its audit."""
    from pslm.core.trace import step

    label = classify(str(result.get("input", "")))
    grammar = label["grammar"] or "none"
    detail = f"tier={label['tier']} grammar={grammar} library-relative=true re-semi-decidable=true"
    updated = dict(result)
    audit = list(updated.get("audit") or [])
    audit.append(step("audit", "math:chomsky", detail))
    updated["audit"] = audit
    return updated
