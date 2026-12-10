"""Phrase structure by induction, and the pieces needed to grade it.

The parser has no rules. It uses one number per pair of neighbouring items:
how much more often they sit side by side than chance would have it
(pointwise mutual information, from the follow-table). To bracket a sentence
it finds the weakest join and cuts there, then does the same to each half.
Words that belong together stay together; the tree falls out of the cuts.
This is the mutual-information parser of Magerman and Marcus (1990).

Grading needs a tree someone else drew. ``read_conllu`` reads a Universal
Dependencies treebank, and ``gold_spans`` turns each word's dependents into
the span they cover. Those spans are the phrases the induced brackets are
compared against. Dependency spans are a stand-in for phrase structure: a
verb's span is its whole clause, so there is no separate verb-phrase span.
"""

from __future__ import annotations


def read_conllu(path) -> list[list[tuple[str, str, int]]]:
    """Sentences as lists of ``(word, part of speech, head position)``. Punctuation is removed.

    Positions are 1-based within the returned sentence; 0 is the root. A word whose head was
    punctuation is re-attached to that punctuation's own head.
    """
    sentences, rows = [], []

    def flush():
        if not rows:
            return
        head_of = {i: h for i, _w, _p, h in rows}
        keep = [r for r in rows if r[2] != "PUNCT"]
        kept = {r[0] for r in keep}
        new = {old: n for n, (old, _w, _p, _h) in enumerate(keep, 1)}
        out = []
        for old, word, pos, head in keep:
            hops = 0
            while head != 0 and head not in kept and hops < 50:
                head = head_of.get(head, 0)
                hops += 1
            out.append((word.lower(), pos, new.get(head, 0)))
        if out:
            sentences.append(out)
        rows.clear()

    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                flush()
                continue
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 8 or not cols[0].isdigit():     # skips ranges like 1-2 and empty nodes like 1.1
                continue
            rows.append((int(cols[0]), cols[1], cols[3], int(cols[6]) if cols[6].isdigit() else 0))
    flush()
    return sentences


def gold_spans(sentence) -> set[tuple[int, int]]:
    """Spans ``(start, end)``, end exclusive, covered by each word and all its dependents.

    Only contiguous spans of two or more words, shorter than the sentence.
    """
    n = len(sentence)
    children: dict[int, list[int]] = {}
    for position, (_w, _p, head) in enumerate(sentence, 1):
        children.setdefault(head, []).append(position)
    spans = set()
    for position in range(1, n + 1):
        members, stack = [], [position]
        while stack:
            node = stack.pop()
            members.append(node)
            stack.extend(children.get(node, []))
        low, high = min(members), max(members)
        if 2 <= len(members) < n and high - low + 1 == len(members):
            spans.add((low - 1, high))
    return spans


def bracket(n: int, join) -> list:
    """Binary tree over positions ``0..n-1``. ``join(i)`` is the strength between items i and i+1.

    The weakest join is cut first. A tie cuts at the leftmost weakest join.
    A leaf is an int; a node is a two-item list.
    """
    strengths = [join(i) for i in range(n - 1)]

    def build(lo: int, hi: int):
        if hi - lo == 1:
            return lo
        cut = min(range(lo, hi - 1), key=lambda i: (strengths[i], i))
        return [build(lo, cut + 1), build(cut + 1, hi)]

    return build(0, n) if n else []


def right_branching(n: int):
    return n - 1 if n == 1 else _chain(0, n, right=True)


def left_branching(n: int):
    return n - 1 if n == 1 else _chain(0, n, right=False)


def _chain(lo: int, hi: int, right: bool):
    if hi - lo == 1:
        return lo
    if right:
        return [lo, _chain(lo + 1, hi, right)]
    return [_chain(lo, hi - 1, right), hi - 1]


def spans_of(tree) -> set[tuple[int, int]]:
    """Every multi-word span of a tree except the whole sentence."""
    found = set()

    def walk(node):
        if isinstance(node, int):
            return node, node + 1
        lo, _ = walk(node[0])
        _, hi = walk(node[1])
        found.add((lo, hi))
        return lo, hi

    if isinstance(tree, list) and tree:
        whole = walk(tree)
        found.discard(whole)
    return found
