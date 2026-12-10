"""Source codes: Shannon code lengths, Shannon-Fano, and Huffman for comparison.

The source coding theorem: no uniquely decodable code has average length below
the entropy H, and one exists with average length below H + 1. Shannon's own
construction gives each symbol ceil(-log2 p) bits. Fano's top-down split is
the code in the 1948 paper's examples. Huffman (1952), a student of Fano,
found the optimal one; it is here because you will want it.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter


def _probabilities(source) -> dict:
    counts = dict(source) if isinstance(source, dict) else Counter(source)
    total = sum(counts.values())
    return {s: c / total for s, c in counts.items() if c > 0}


def shannon_lengths(source) -> dict:
    return {s: max(1, math.ceil(-math.log2(p))) for s, p in _probabilities(source).items()}


def _canonical(lengths: dict) -> dict:
    """Prefix code with the given lengths (they must satisfy Kraft's inequality)."""
    code, value, previous = {}, 0, 0
    for symbol, length in sorted(lengths.items(), key=lambda kv: (kv[1], repr(kv[0]))):
        value <<= length - previous
        code[symbol] = format(value, f"0{length}b")
        value += 1
        previous = length
    return code


def shannon_code(source) -> dict:
    return _canonical(shannon_lengths(source))


def shannon_fano_code(source) -> dict:
    items = sorted(_probabilities(source).items(), key=lambda kv: (-kv[1], repr(kv[0])))
    code = {s: "" for s, _ in items}

    def split(group):
        if len(group) < 2:
            return
        total, running, cut, best = sum(p for _, p in group), 0.0, 1, math.inf
        for i in range(1, len(group)):
            running += group[i - 1][1]
            if abs(total - 2 * running) < best:
                best, cut = abs(total - 2 * running), i
        for s, _ in group[:cut]:
            code[s] += "0"
        for s, _ in group[cut:]:
            code[s] += "1"
        split(group[:cut]); split(group[cut:])

    split(items)
    if len(items) == 1:
        code[items[0][0]] = "0"
    return code


def huffman_code(source) -> dict:
    probabilities = _probabilities(source)
    if len(probabilities) == 1:
        return {next(iter(probabilities)): "0"}
    heap = [(p, i, {s: ""}) for i, (s, p) in enumerate(sorted(probabilities.items(), key=lambda kv: repr(kv[0])))]
    heapq.heapify(heap)
    tick = len(heap)
    while len(heap) > 1:
        p0, _, a = heapq.heappop(heap)
        p1, _, b = heapq.heappop(heap)
        merged = {s: "0" + c for s, c in a.items()}
        merged.update({s: "1" + c for s, c in b.items()})
        heapq.heappush(heap, (p0 + p1, tick, merged))
        tick += 1
    return heap[0][2]


def encode(message, code: dict) -> str:
    return "".join(code[s] for s in message)


def decode(bits: str, code: dict) -> list:
    reverse = {v: k for k, v in code.items()}
    out, word = [], ""
    for bit in bits:
        word += bit
        if word in reverse:
            out.append(reverse[word]); word = ""
    if word:
        raise ValueError("bits end in the middle of a code word")
    return out


def average_length(source, code: dict) -> float:
    return sum(p * len(code[s]) for s, p in _probabilities(source).items())


def kraft_sum(code: dict) -> float:
    """At most 1 for any uniquely decodable code."""
    return sum(2.0 ** -len(word) for word in code.values())
