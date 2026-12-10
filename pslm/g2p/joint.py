"""A weighted finite-state transducer for spelling-to-sound, learned by counting.

This is the classical joint-sequence method (Bisani and Ney; Phonetisaurus is
the well-known implementation). No network. Three steps.

1. Align. Each training word is aligned so that every letter emits 0, 1 or 2
   phonemes (``pslm.baselines.aligned_backoff`` does this by
   expectation-maximisation). A letter with its phonemes is one arc label,
   written ``letter|phonemes``: ``c|K``, ``x|K S``, ``e|`` (silent).

2. Count. A word is now a sequence of arc labels. Count how often each label
   follows each history of up to ``order - 1`` labels. The estimate is
   Witten-Bell interpolation, which has no setting to tune:

       P(g | h) = ( count(h, g) + T(h) * P(g | shorter h) ) / ( count(h) + T(h) )

   where ``T(h)`` is the number of different labels seen after ``h``.

3. Search. The transducer's states are label histories. Reading a letter
   follows an arc whose input is that letter; the arc writes its phonemes and
   costs ``-log2 P``. The answer is the cheapest path through the word, found
   by a beam search that merges paths ending in the same state.

Unlike the back-off table, each choice depends on the sounds already chosen,
not only on the neighbouring letters. Unlike the vendored transcriptor (a
deterministic, unweighted Mealy machine), this machine is weighted and offers
several arcs per letter. ``explain`` returns the arc, its cost, and the
length of history that was actually found in training, for every letter.
"""

from __future__ import annotations

import math

from pslm.baselines.aligned_backoff import AlignedBackoff

BOS, EOS = 0, 1


class JointTransducer:
    name = "joint_transducer"

    def __init__(self, order: int = 5, beam: int = 24, em_iterations: int = 6):
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self.beam = beam
        self.em_iterations = em_iterations
        self.labels: list[str] = ["<s>", "</s>"]
        self.index: dict[str, int] = {"<s>": BOS, "</s>": EOS}
        self.by_letter: dict[str, list[int]] = {}
        self.output: list[str] = ["", ""]
        # One table per history length k: history-key -> [total, distinct], and (history-key, label) -> count.
        self.context: list[dict[int, list[int]]] = []
        self.count: list[dict[int, int]] = []
        self.trained_words = 0
        self.unalignable = 0
        self._cache: dict[tuple[tuple[int, ...], int], tuple[float, int]] = {}

    # ---- training --------------------------------------------------------

    def _label(self, letter: str, chunk: str) -> int:
        name = letter + "|" + chunk
        found = self.index.get(name)
        if found is None:
            found = len(self.labels)
            self.index[name] = found
            self.labels.append(name)
            self.output.append(chunk)
            self.by_letter.setdefault(letter, []).append(found)
        return found

    def _key(self, history) -> int:
        key = 0
        for label in history:
            key = key * self._base + label + 1
        return key

    def fit(self, lexicon: dict[str, str], aligner: AlignedBackoff | None = None) -> None:
        """``lexicon`` maps a lowercase word to its space-separated phonemes."""
        if aligner is None:
            aligner = AlignedBackoff(self.em_iterations)
            aligner.fit(lexicon)
        sequences = []
        self.trained_words = self.unalignable = 0
        for word, pron in sorted(lexicon.items()):
            chunks = aligner.align(word, pron.split()) if word and pron else None
            if chunks is None:
                self.unalignable += 1
                continue
            self.trained_words += 1
            sequences.append([self._label(letter, chunk) for letter, chunk in zip(word, chunks)])
        self._base = len(self.labels) + 1
        self.context = [dict() for _ in range(self.order)]
        self.count = [dict() for _ in range(self.order)]
        for sequence in sequences:
            padded = [BOS] * (self.order - 1) + sequence + [EOS]
            for position in range(self.order - 1, len(padded)):
                label = padded[position]
                for k in range(self.order):
                    key = self._key(padded[position - k : position])
                    pair = key * self._base + label
                    counts = self.count[k]
                    seen = counts.get(pair, 0)
                    counts[pair] = seen + 1
                    entry = self.context[k].get(key)
                    if entry is None:
                        self.context[k][key] = [1, 1]
                    else:
                        entry[0] += 1
                        if not seen:
                            entry[1] += 1
        self._cache.clear()

    def entries(self) -> int:
        """Arc counts stored, over every history length."""
        return sum(len(table) for table in self.count)

    # ---- estimate --------------------------------------------------------

    def prob(self, history: tuple[int, ...], label: int) -> tuple[float, int]:
        """``(P(label | history), longest history length found in training)``."""
        cached = self._cache.get((history, label))
        if cached is not None:
            return cached
        value = 1.0 / len(self.labels)
        used = -1
        for k in range(self.order):
            key = self._key(history[len(history) - k :] if k else ())
            entry = self.context[k].get(key)
            if entry is None:
                break
            total, distinct = entry
            value = (self.count[k].get(key * self._base + label, 0) + distinct * value) / (total + distinct)
            used = k
        self._cache[(history, label)] = (value, used)
        return value, used

    # ---- search ----------------------------------------------------------

    def _best_path(self, letters: str):
        start = (BOS,) * (self.order - 1)
        beam = {start: (0.0, None)}
        for letter in letters:
            candidates = self.by_letter.get(letter)
            if not candidates:
                return None
            grown: dict[tuple[int, ...], tuple[float, tuple]] = {}
            for history, (cost, back) in beam.items():
                for label in candidates:
                    step = cost - math.log2(self.prob(history, label)[0])
                    state = (history + (label,))[1:] if self.order > 1 else ()
                    held = grown.get(state)
                    if held is None or step < held[0]:
                        grown[state] = (step, (label, history, back))
            if len(grown) > self.beam:
                keep = sorted(grown.items(), key=lambda item: (item[1][0], item[0]))[: self.beam]
                grown = dict(keep)
            beam = grown
        best = None
        for history, (cost, back) in sorted(beam.items()):
            total = cost - math.log2(self.prob(history, EOS)[0])
            if best is None or total < best[0]:
                best = (total, back)
        path = []
        back = best[1]
        while back is not None:
            label, history, back = back
            path.append((label, history))
        path.reverse()
        return best[0], path

    def explain(self, text: str) -> list[dict]:
        """One row per letter: the arc taken, its cost in bits, and the history length that supported it."""
        letters = "".join(ch for ch in text.strip().lower() if ch.isalpha())
        found = self._best_path(letters) if letters else None
        if found is None:
            return []
        rows = []
        for label, history in found[1]:
            value, used = self.prob(history, label)
            letter, _, chunk = self.labels[label].partition("|")
            rows.append({"bits": round(-math.log2(value), 3), "history_used": used, "letter": letter, "sounds": chunk})
        return rows

    def predict(self, task: str, text: str) -> str:
        if task != "spelling-to-sound":
            return "unknown"
        letters = "".join(ch for ch in text.strip().lower() if ch.isalpha())
        found = self._best_path(letters) if letters else None
        if found is None:
            return "unknown"
        return " ".join(self.output[label] for label, _history in found[1] if self.output[label])

    def parameter_count(self) -> int:
        return self.entries()
