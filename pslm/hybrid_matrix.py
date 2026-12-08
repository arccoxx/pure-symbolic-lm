"""One interface over every shipped mode, plus a train-only meta-router.

Combination policies are separate modes. ``symbolic+X:abstain`` calls X only
when the symbolic core abstains for a reason other than ambiguity or
contradiction. ``symbolic+X:confidence`` also lets X break a same-span spelling
tie, and only by picking a core candidate. ``:defer`` is abstain for a
cybernetic table. ``:replace`` is the reservoir's existing rule: a readout
string replaces an unambiguous pronunciation.

The meta-router is one more scored mode. Its table is fit on training rows
only. Ambiguous spellings and contradictions stay on the symbolic core.

Nothing in ``pslm.core`` imports this module. Importing it does not import
``pslm.neural``; neural code is loaded only when a mode that needs it runs.
"""

from __future__ import annotations

import json
import resource
from pathlib import Path

from pslm.bench.scoring import similarity
from pslm.core.trace import step

FIELD_BASELINES = ("mlp", "tiny_transformer", "cybernetic_v1")
HEADLINE = "cybernetic_reservoir"

MODES = (
    "symbolic",
    "mlp",
    "symbolic+mlp:abstain",
    "symbolic+mlp:confidence",
    "tiny_transformer",
    "symbolic+tiny_transformer:abstain",
    "symbolic+tiny_transformer:confidence",
    "cybernetic_v1",
    "symbolic+cybernetic_v1:defer",
    "cybernetic_reservoir",
    "symbolic+cybernetic_reservoir:replace",
    "symbolic+cybernetic_reservoir:defer",
    "self_supervised",
    "symbolic+time_neurons",
    "symbolic+continuum",
    "symbolic+hyperfields",
    "symbolic+transformer",
    "retrieval",
    "meta_router",
)

ROUTER_CHOICES = tuple(mode for mode in MODES if mode != "meta_router")

NEURAL_MODES = {
    "symbolic+time_neurons": "time_neurons",
    "symbolic+continuum": "continuum",
    "symbolic+hyperfields": "hyperfields",
    "symbolic+transformer": "transformer",
}

POLICIES = {
    "symbolic": (
        "Frozen symbolic core alone. No learned fallback. Ambiguous spellings "
        "and contradictions are unknown and the trace lists every reading or edge."
    ),
    "mlp": (
        "Historical MLP sequence decoder. It does not see the stack or the "
        "homograph table, so an ambiguous spelling can receive a guess. This is "
        "a field baseline, not a symbolic combination."
    ),
    "symbolic+mlp:abstain": (
        "Symbolic first. The MLP runs only when the symbolic status is unknown "
        "and the input is not an ambiguous spelling or a contradiction. A "
        "confident symbolic answer is kept."
    ),
    "symbolic+mlp:confidence": (
        "Symbolic first. Status ok with no same-span spelling tie is kept. On "
        "a same-span tie the MLP may select only one of those tied candidates. "
        "On a non-ambiguous unknown the MLP may emit a new string. Ambiguous "
        "input and contradictions stay unknown."
    ),
    "tiny_transformer": (
        "Historical one-layer torch transformer over characters. It does not "
        "see the stack. If torch is not installed the mode returns unknown and "
        "the trace says so. This is a field baseline."
    ),
    "symbolic+tiny_transformer:abstain": (
        "Symbolic first. The tiny transformer runs only when the symbolic "
        "status is unknown and the input is not ambiguous or a contradiction."
    ),
    "symbolic+tiny_transformer:confidence": (
        "Symbolic first. A same-span tie may be broken only by a tiny-transformer "
        "string that is already one of the tied candidates. Non-ambiguous "
        "unknowns may take a new string. Ambiguous input stays unknown."
    ),
    "cybernetic_v1": (
        "Historical explicit NRL table. Unambiguous spellings are read from "
        "the fitted table. Homographs stay unknown and list both readings. "
        "Every other task stays on the symbolic core. This is the explicit "
        "rule table the field ships."
    ),
    "symbolic+cybernetic_v1:defer": (
        "Symbolic first. The v1 table is consulted only when spelling-to-sound "
        "is unknown and the spelling is not ambiguous. A symbolic hit is kept."
    ),
    "cybernetic_reservoir": (
        "Headline reservoir. The integer substrate stays frozen. On unambiguous "
        "spelling-to-sound, a readout string other than unknown replaces the "
        "symbolic pronunciation. If the readout abstains, the symbolic answer "
        "stands. Homographs and contradictions stay unknown. Other tasks stay symbolic."
    ),
    "symbolic+cybernetic_reservoir:replace": (
        "Same combination as cybernetic_reservoir. The readout replaces an "
        "unambiguous symbolic pronunciation when it emits a string. The name "
        "exists so the replace policy is not implicit."
    ),
    "symbolic+cybernetic_reservoir:defer": (
        "Symbolic first. The readout is used only when spelling-to-sound is "
        "unknown and the spelling is not ambiguous. A symbolic hit is not replaced."
    ),
    "self_supervised": (
        "Discrete next-symbol table from the self-supervised fitter. It does "
        "not consult the homograph list. Learned float parameters stay 0."
    ),
    "symbolic+time_neurons": (
        "Symbolic candidates re-ranked by the time-neuron substrate. The ranker "
        "cannot emit a string the core did not offer. Unknown and contradiction stay unknown."
    ),
    "symbolic+continuum": (
        "Symbolic candidates re-ranked by the continuum substrate. The ranker "
        "cannot emit a string the core did not offer. Unknown and contradiction stay unknown."
    ),
    "symbolic+hyperfields": (
        "Symbolic candidates re-ranked by the hyperfields substrate. The ranker "
        "cannot emit a string the core did not offer. Unknown and contradiction stay unknown."
    ),
    "symbolic+transformer": (
        "The small tie router. It may change a spelling only when two rules "
        "consume the same span. Otherwise it repeats the core. Ambiguous spellings stay unknown."
    ),
    "retrieval": (
        "Phrasebook and ontology come from the symbolic stack. Spelling and "
        "word composition come from a separate MLP, which does not see the "
        "homograph table. This is the existing retrieval baseline."
    ),
    "meta_router": (
        "Another scored mode. The key is task, symbolic status, whether the "
        "input is ambiguous, and whether a same-span tie exists. The chosen "
        "mode is the one with the best exact count on training rows with that "
        "key, then partial credit, then fewer learned parameters, then the "
        "mode name. Ambiguous input and contradictions are not delegated. "
        "Held-out v2 and the stress set are not read while the table is fit."
    ),
}

TASKS = ("spelling-to-sound", "word-composition", "phrasebook", "ontology")
_MLP_MODES = {"mlp", "symbolic+mlp:abstain", "symbolic+mlp:confidence"}
_TINY_MODES = {
    "tiny_transformer",
    "symbolic+tiny_transformer:abstain",
    "symbolic+tiny_transformer:confidence",
}
_V1_MODES = {"cybernetic_v1", "symbolic+cybernetic_v1:defer"}
_RESERVOIR_MODES = {
    "cybernetic_reservoir",
    "symbolic+cybernetic_reservoir:replace",
    "symbolic+cybernetic_reservoir:defer",
}


class EvaluationView:
    """Held-out and stress rows. Any read during fitting is counted and refused."""

    def __init__(self, rows):
        self._rows = [row for row in rows]
        self.fit_accesses = 0
        self._fitting = False

    def begin_fit(self) -> None:
        self._fitting = True

    def end_fit(self) -> None:
        self._fitting = False

    def _touch(self) -> None:
        if self._fitting:
            self.fit_accesses += 1
            raise RuntimeError("fit path accessed held-out or stress")

    def __iter__(self):
        self._touch()
        return iter(self._rows)

    def __len__(self) -> int:
        self._touch()
        return len(self._rows)

    def rows(self) -> list:
        """Evaluation read. Illegal while a fit is in progress."""
        self._touch()
        return self._rows


def shell(result: dict, core: dict) -> dict:
    """Flag-on wrapper. The nested core object is the frozen engine answer."""
    trace = list(result.get("trace") or [])
    trace.append(step("hybrid", "flag", "hybrid flag on; default mode symbolic; matrix not fitted"))
    return {
        "core": core,
        "hybrid": {"enabled": True, "fitted": False, "mode": "symbolic"},
        "input": result["input"],
        "output": result["output"],
        "status": result["status"],
        "task": result["task"],
        "trace": trace,
    }


def _row_key(row: dict) -> tuple[str, str]:
    return (str(row.get("task", "")), str(row.get("input", "")).strip().lower())


def _samples_from_rows(rows: list[dict]):
    from pslm.selfsup.corpus import make_sample

    samples = []
    for row in rows:
        task = row["task"]
        text = str(row["input"]).strip().lower()
        gold = str(row.get("gold", ""))
        if task == "spelling-to-sound":
            symbols = tuple(text) + ("|",) + tuple(gold.split()) + ("$",)
        elif task == "word-composition":
            symbols = tuple(text) + ("|",) + tuple(part for part in gold.split("+") if part) + ("$",)
        elif task == "phrasebook":
            symbols = tuple(text.split()) + ("|",) + tuple(gold.split()) + ("$",)
        elif task == "ontology":
            parts = text.split()
            if len(parts) != 2 or not gold:
                continue
            symbols = (parts[0], parts[1], gold, "$")
        else:
            continue
        samples.append(make_sample(task, text, symbols))
    return tuple(samples)


class HybridMatrix:
    """Fitted components and the train-only routing table."""

    def __init__(self, engine):
        self.engine = engine
        self.mlp = None
        self.tiny = None
        self.retrieval = None
        self.v1 = None
        self.v1_bytes = 0
        self.v1_report: dict = {}
        self.reservoir = None
        self.selfsup = None
        self.selfsup_bytes = b""
        self.selfsup_cells = 0
        self.neural: dict = {}
        self.table: dict = {}
        self.defaults: dict = {}
        self._excluded: set[tuple[str, str]] = set()

    def fit(
        self,
        train_rows: list[dict],
        banned: EvaluationView,
        *,
        v1_rows: list[dict] | None = None,
        v1_budget: int = 0,
        v1_artifact: Path | None = None,
        reservoir_model=None,
        reservoir_spec=None,
        self_supervised=None,
        excluded_keys: set[tuple[str, str]] | None = None,
    ) -> None:
        """Fit components and the router.

        ``banned`` is armed for the whole call. This method does not open
        held-out or stress files. Pass ``excluded_keys`` to drop training
        rows that the caller already identified as evaluation items.
        """
        banned.begin_fit()
        try:
            self._excluded = set(excluded_keys or ())
            rows = [row for row in train_rows if _row_key(row) not in self._excluded]
            self._fit_components(
                rows,
                v1_rows=v1_rows,
                v1_budget=v1_budget,
                v1_artifact=v1_artifact,
                reservoir_model=reservoir_model,
                reservoir_spec=reservoir_spec,
                self_supervised=self_supervised,
            )
            self._fit_router_unlocked(rows)
        finally:
            banned.end_fit()

    def fit_router(self, train_rows: list[dict], banned: EvaluationView) -> None:
        """Refit only the routing table. Components stay as they are."""
        banned.begin_fit()
        try:
            rows = [row for row in train_rows if _row_key(row) not in self._excluded]
            self._fit_router_unlocked(rows)
        finally:
            banned.end_fit()

    def policy_bytes(self) -> bytes:
        payload = {
            "constraint": "ambiguous or contradiction stays on the symbolic core",
            "defaults": {task: self.defaults[task]["mode"] for task in sorted(self.defaults)},
            "table": [
                {
                    "ambiguous": key[2],
                    "exact": row["exact"],
                    "mode": row["mode"],
                    "n": row["n"],
                    "partial_micro": row["partial_micro"],
                    "status": key[1],
                    "task": key[0],
                    "tie": key[3],
                }
                for key, row in sorted(self.table.items(), key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3]))
            ],
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")

    def parameter_report(self) -> dict:
        components = self._component_sizes()
        own_parameters = len(self.table)
        own_bytes = len(self.policy_bytes())
        learned = own_parameters + sum(item["learned_parameters"] for item in components.values())
        table_bytes = own_bytes + sum(item["table_bytes"] for item in components.values())
        return {
            "components": components,
            "learned_parameters": learned,
            "own": {"learned_parameters": own_parameters, "table_bytes": own_bytes},
            "table_bytes": table_bytes,
            "torch": torch_report(),
        }

    def answer(self, mode: str, task: str, text: str, engine=None) -> dict:
        if mode not in MODES:
            raise KeyError(mode)
        eng = engine or self.engine
        if mode == "meta_router":
            return self._route(task, text, eng)
        return self._dispatch(mode, task, text, eng)

    def _fit_components(
        self,
        rows,
        *,
        v1_rows,
        v1_budget,
        v1_artifact,
        reservoir_model,
        reservoir_spec,
        self_supervised,
    ) -> None:
        from pslm.baselines.mlp import MLPBaseline
        from pslm.baselines.retrieval import RetrievalBaseline
        from pslm.baselines.transformer import TinyTransformer
        from pslm.core.cybernetic import CyberneticCore
        from pslm.neural.layer import prepare

        self.mlp = MLPBaseline("cpu")
        self.mlp.fit(rows)
        self.retrieval = RetrievalBaseline(self.engine, "cpu")
        self.retrieval.fit(rows)
        self.tiny = TinyTransformer()
        if self.tiny.available:
            self.tiny.fit(rows)
        self.v1 = CyberneticCore.from_stack(self.engine.root, engine=self.engine)
        self.v1.engine = self.engine
        v1_source = list(rows if v1_rows is None else v1_rows)
        v1_source = [row for row in v1_source if _row_key(row) not in self._excluded]
        self.v1_report = self.v1.fit(v1_source, budget=v1_budget, artifact=v1_artifact)
        self.v1_bytes = int(self.v1_report.get("fitted_table_bytes") or 0)
        self.neural = {name: prepare(name, "cpu", self.engine, rows) for name in NEURAL_MODES.values()}
        if self_supervised is not None:
            self.selfsup = self_supervised
            result = getattr(self_supervised, "result", None)
            if result is not None and hasattr(result, "canonical_bytes"):
                self.selfsup_bytes = result.canonical_bytes()
                self.selfsup_cells = len(result.choices)
            else:
                self.selfsup_bytes = b""
                self.selfsup_cells = 0
        else:
            self._fit_selfsup(rows)
        if reservoir_model is not None:
            self.reservoir = reservoir_model
        else:
            self._fit_reservoir(rows, reservoir_spec)

    def _fit_selfsup(self, rows: list[dict]) -> None:
        from pslm.selfsup.fit import fit_stream, positions_of, unambiguous_probe
        from pslm.selfsup.predict import Table

        positions = []
        for sample in _samples_from_rows(rows):
            positions.extend(positions_of(sample.task, sample.symbols))
        result = fit_stream(positions, unambiguous_probe(positions), budget=100000, max_epochs=4)
        self.selfsup = Table(result)
        self.selfsup.result = result
        self.selfsup_bytes = result.canonical_bytes()
        self.selfsup_cells = len(result.choices)

    def _fit_reservoir(self, rows: list[dict], spec) -> None:
        from pslm.reservoir.readout import fit_readout
        from pslm.reservoir.spec import mode_spec
        from pslm.reservoir.substrate import Reservoir
        from pslm.selfsup.corpus import Corpus

        chosen = spec if spec is not None else mode_spec("cybernetic_reservoir")
        samples = _samples_from_rows(rows)
        corpus = Corpus(samples, ())
        self.reservoir = fit_readout(corpus, Reservoir.generate(chosen), budget=100000, max_epochs=4)

    def _fit_router_unlocked(self, rows: list[dict]) -> None:
        grouped: dict[tuple, dict] = {}
        by_task: dict[str, dict] = {}
        for row in rows:
            task = row["task"]
            text = row["input"]
            gold = str(row.get("gold", ""))
            symbolic = self._symbolic(task, text, self.engine)
            key = self._feature_key(symbolic, self.engine)
            bucket = grouped.setdefault(key, {"n": 0, "stats": {mode: [0, 0] for mode in ROUTER_CHOICES}})
            task_bucket = by_task.setdefault(task, {"n": 0, "stats": {mode: [0, 0] for mode in ROUTER_CHOICES}})
            bucket["n"] += 1
            task_bucket["n"] += 1
            for mode in ROUTER_CHOICES:
                output = self._dispatch(mode, task, text, self.engine)["output"]
                exact = 1 if output == gold else 0
                micro = int(round(similarity(output, gold) * 1_000_000))
                bucket["stats"][mode][0] += exact
                bucket["stats"][mode][1] += micro
                task_bucket["stats"][mode][0] += exact
                task_bucket["stats"][mode][1] += micro
        self.table = {}
        for key, bucket in grouped.items():
            mode, reason = self._choose(bucket["stats"], bucket["n"])
            self.table[key] = {
                "exact": bucket["stats"][mode][0],
                "mode": mode,
                "n": bucket["n"],
                "partial_micro": bucket["stats"][mode][1],
                "reason": reason,
            }
        self.defaults = {}
        for task, bucket in by_task.items():
            mode, reason = self._choose(bucket["stats"], bucket["n"])
            self.defaults[task] = {
                "mode": mode,
                "n": bucket["n"],
                "reason": "task default " + reason,
            }

    def _choose(self, stats: dict, n: int) -> tuple[str, str]:
        ranked = sorted(
            ROUTER_CHOICES,
            key=lambda mode: (
                -stats[mode][0],
                -stats[mode][1],
                self._cost(mode)[0],
                self._cost(mode)[1],
                mode,
            ),
        )
        winner = ranked[0]
        runner = ranked[1]
        reason = (
            f"train n={n} chose {winner} exact {stats[winner][0]}/{n} "
            f"partial_micro {stats[winner][1]} over {runner} exact {stats[runner][0]}/{n}"
        )
        return winner, reason

    def _cost(self, mode: str) -> tuple[int, int]:
        sizes = self._component_sizes()
        if mode == "symbolic":
            return (0, 0)
        if mode in _MLP_MODES:
            item = sizes["mlp"]
        elif mode in _TINY_MODES:
            item = sizes["tiny_transformer"]
        elif mode in _V1_MODES:
            item = sizes["cybernetic_v1"]
        elif mode in _RESERVOIR_MODES:
            item = sizes["cybernetic_reservoir"]
        else:
            item = sizes.get(mode, {"learned_parameters": 0, "table_bytes": 0})
        return (int(item["learned_parameters"]), int(item["table_bytes"]))

    def _component_sizes(self) -> dict:
        mlp_n = self.mlp.parameter_count() if self.mlp is not None else 0
        tiny_n = self.tiny.parameter_count() if self.tiny is not None and self.tiny.available else 0
        if self.reservoir is not None:
            readout = len(self.reservoir.readout_bytes())
            substrate = len(self.reservoir.reservoir.substrate_bytes())
            reservoir_learned = self.reservoir.learned_parameters()
        else:
            readout = 0
            substrate = 0
            reservoir_learned = 0
        sizes = {
            "mlp": {"learned_parameters": mlp_n, "table_bytes": 0},
            "tiny_transformer": {"learned_parameters": tiny_n, "table_bytes": 0},
            "cybernetic_v1": {"learned_parameters": 0, "table_bytes": self.v1_bytes},
            "cybernetic_reservoir": {
                "learned_parameters": reservoir_learned,
                "readout_bytes": readout,
                "reservoir_bytes": substrate,
                "table_bytes": readout + substrate,
            },
            "self_supervised": {
                "discrete_cells": self.selfsup_cells,
                "learned_parameters": 0,
                "table_bytes": len(self.selfsup_bytes),
            },
            "retrieval": {
                "learned_parameters": self.retrieval.parameter_count() if self.retrieval is not None else 0,
                "table_bytes": 0,
            },
        }
        for mode, name in NEURAL_MODES.items():
            substrate_obj = self.neural.get(name)
            if substrate_obj is None:
                learned = 0
            else:
                weights = getattr(getattr(substrate_obj, "ranker", None), "weights", []) or []
                learned = int(substrate_obj.parameter_count()) + len(weights)
            sizes[mode] = {"learned_parameters": learned, "table_bytes": 0}
        return sizes

    def _route(self, task: str, text: str, engine) -> dict:
        symbolic = self._symbolic(task, text, engine)
        if self._blocked(symbolic, engine):
            choice = "symbolic"
            reason = "constraint: ambiguous or contradiction stays unknown; the fitted table is not consulted"
        else:
            key = self._feature_key(symbolic, engine)
            row = self.table.get(key)
            if row is not None:
                choice = row["mode"]
                reason = row["reason"]
            elif task in self.defaults:
                choice = self.defaults[task]["mode"]
                reason = self.defaults[task]["reason"]
            else:
                choice = "symbolic"
                reason = "unseen key; symbolic core"
        inner = self._dispatch(choice, task, text, engine)
        trace = list(inner["trace"])
        trace.append(step("hybrid", "router", reason))
        audit = {
            "choice": choice,
            "inner_mode": inner["audit"]["mode"],
            "inner_reason": inner["audit"]["reason"],
            "mode": "meta_router",
            "policy": POLICIES["meta_router"],
            "reason": reason,
        }
        return {
            "audit": audit,
            "candidates": list(inner.get("candidates") or []),
            "input": inner["input"],
            "output": inner["output"],
            "status": inner["status"],
            "task": inner["task"],
            "trace": trace,
        }

    def _dispatch(self, mode: str, task: str, text: str, engine) -> dict:
        if mode == "symbolic":
            return self._keep(self._symbolic(task, text, engine), mode, "symbolic answer")
        if mode == "mlp":
            return self._from_learner(task, text, engine, mode, self._mlp_string(task, text), "mlp")
        if mode == "tiny_transformer":
            return self._from_learner(task, text, engine, mode, self._tiny_string(task, text), "tiny_transformer")
        if mode == "retrieval":
            return self._from_learner(task, text, engine, mode, self._retrieval_string(task, text), "retrieval")
        if mode == "self_supervised":
            return self._self_supervised(task, text, engine)
        if mode in {"symbolic+mlp:abstain", "symbolic+tiny_transformer:abstain"}:
            learner = self._mlp_string if "mlp" in mode else self._tiny_string
            return self._abstain(mode, task, text, engine, learner)
        if mode in {"symbolic+mlp:confidence", "symbolic+tiny_transformer:confidence"}:
            learner = self._mlp_string if "mlp" in mode else self._tiny_string
            return self._confidence(mode, task, text, engine, learner)
        if mode == "cybernetic_v1":
            return self._v1_table(task, text, engine)
        if mode == "symbolic+cybernetic_v1:defer":
            return self._v1_defer(task, text, engine)
        if mode in {"cybernetic_reservoir", "symbolic+cybernetic_reservoir:replace"}:
            return self._reservoir_replace(mode, task, text, engine)
        if mode == "symbolic+cybernetic_reservoir:defer":
            return self._reservoir_defer(task, text, engine)
        if mode in NEURAL_MODES:
            return self._neural(mode, task, text, engine)
        raise KeyError(mode)

    def _symbolic(self, task: str, text: str, engine) -> dict:
        return engine.answer(task, text)

    def _blocked(self, symbolic: dict, engine) -> bool:
        return self._is_ambiguous(symbolic, engine) or symbolic.get("status") == "contradiction"

    def _is_ambiguous(self, symbolic: dict, engine) -> bool:
        if symbolic.get("status") == "contradiction":
            return True
        if symbolic.get("task") == "spelling-to-sound":
            readings = engine.homographs.get(str(symbolic.get("input", "")).strip().lower())
            if readings and len(readings) >= 2:
                return True
        for item in symbolic.get("trace") or []:
            if str(item.get("id", "")).startswith("ambig:"):
                return True
        return False

    def _feature_key(self, symbolic: dict, engine) -> tuple:
        ambiguous = self._is_ambiguous(symbolic, engine)
        tie = False
        if not ambiguous and symbolic.get("status") == "ok" and symbolic.get("task") == "spelling-to-sound":
            from pslm.neural.transformer_router import length_tie_candidates

            tied = length_tie_candidates(engine.rules, symbolic.get("input", ""))
            tie = bool(tied and len(tied) >= 2)
        return (symbolic.get("task"), symbolic.get("status"), ambiguous, tie)

    def _keep(self, symbolic: dict, mode: str, reason: str) -> dict:
        return self._seal(symbolic, symbolic["output"], symbolic["status"], list(symbolic.get("trace") or []), mode, reason)

    def _seal(self, source: dict, output: str, status: str, trace: list, mode: str, reason: str) -> dict:
        full = list(trace)
        full.append(step("hybrid", f"mode:{mode}", reason))
        candidates = list(source.get("candidates") or [])
        if output and output not in candidates:
            candidates.append(output)
        return {
            "audit": {"mode": mode, "policy": POLICIES[mode], "reason": reason},
            "candidates": candidates,
            "input": source["input"],
            "output": output,
            "status": status,
            "task": source["task"],
            "trace": full,
        }

    def _from_learner(self, task: str, text: str, engine, mode: str, output: str, layer: str) -> dict:
        symbolic = self._symbolic(task, text, engine)
        if not output or output == "unknown":
            return self._seal(
                symbolic,
                "unknown",
                "unknown",
                list(symbolic.get("trace") or []),
                mode,
                f"{layer} returned unknown",
            )
        trace = [item for item in symbolic.get("trace") or [] if item.get("layer") == "letter"]
        trace.append(step(layer, "predict", output))
        return self._seal(symbolic, output, "ok", trace, mode, f"{layer} standalone prediction")

    def _abstain(self, mode: str, task: str, text: str, engine, learner) -> dict:
        symbolic = self._symbolic(task, text, engine)
        if self._blocked(symbolic, engine):
            return self._keep(symbolic, mode, "ambiguous or contradiction stays unknown")
        if symbolic.get("status") == "ok":
            return self._keep(symbolic, mode, "symbolic status ok; learner not called")
        return self._fallback(symbolic, mode, learner(task, text), "symbolic abstained; learner called")

    def _confidence(self, mode: str, task: str, text: str, engine, learner) -> dict:
        symbolic = self._symbolic(task, text, engine)
        if self._blocked(symbolic, engine):
            return self._keep(symbolic, mode, "ambiguous or contradiction stays unknown")
        if symbolic.get("status") == "ok":
            tied = None
            if symbolic.get("task") == "spelling-to-sound":
                from pslm.neural.transformer_router import length_tie_candidates

                tied = length_tie_candidates(engine.rules, symbolic.get("input", ""))
            if not tied or len(tied) < 2:
                return self._keep(symbolic, mode, "symbolic answer is confident; learner not called")
            generated = learner(task, text)
            if generated in tied:
                trace = list(symbolic.get("trace") or [])
                trace.append(step("hybrid", "tie", generated))
                return self._seal(symbolic, generated, "ok", trace, mode, "same-span tie broken by a core candidate")
            return self._keep(symbolic, mode, "same-span tie; learner output is not a tied candidate")
        return self._fallback(symbolic, mode, learner(task, text), "symbolic abstained; learner called")

    def _fallback(self, symbolic: dict, mode: str, generated: str, reason: str) -> dict:
        if not generated or generated == "unknown":
            return self._keep(symbolic, mode, reason + "; learner returned unknown")
        trace = [item for item in symbolic.get("trace") or [] if item.get("layer") == "letter"]
        trace.append(step("hybrid", "fallback", generated))
        return self._seal(symbolic, generated, "ok", trace, mode, reason)

    def _mlp_string(self, task: str, text: str) -> str:
        if self.mlp is None:
            return "unknown"
        return self.mlp.predict(task, text)

    def _tiny_string(self, task: str, text: str) -> str:
        if self.tiny is None or not self.tiny.available:
            return "unknown"
        return self.tiny.predict(task, text)

    def _retrieval_string(self, task: str, text: str) -> str:
        if self.retrieval is None:
            return "unknown"
        return self.retrieval.predict(task, text)

    def _self_supervised(self, task: str, text: str, engine) -> dict:
        symbolic = self._symbolic(task, text, engine)
        if self.selfsup is None:
            return self._keep(symbolic, "self_supervised", "self-supervised table is not fitted")
        output = self.selfsup.answer(task, text)
        if not output or output == "unknown":
            return self._seal(
                symbolic,
                "unknown",
                "unknown",
                list(symbolic.get("trace") or []),
                "self_supervised",
                "self-supervised table abstained",
            )
        trace = [item for item in symbolic.get("trace") or [] if item.get("layer") == "letter"]
        trace.append(step("self_supervised", "table", output))
        return self._seal(symbolic, output, "ok", trace, "self_supervised", "self-supervised next-symbol table")

    def _v1_table(self, task: str, text: str, engine) -> dict:
        symbolic = self._symbolic(task, text, engine)
        if self.v1 is None:
            return self._keep(symbolic, "cybernetic_v1", "v1 table is not fitted")
        got = self.v1.answer(engine, task, text)
        return self._seal(
            got,
            got["output"],
            got["status"],
            list(got.get("trace") or []),
            "cybernetic_v1",
            "explicit rule table on unambiguous spelling; other tasks stay symbolic",
        )

    def _v1_defer(self, task: str, text: str, engine) -> dict:
        symbolic = self._symbolic(task, text, engine)
        mode = "symbolic+cybernetic_v1:defer"
        if self._blocked(symbolic, engine) or symbolic.get("status") == "ok" or task != "spelling-to-sound":
            if self._blocked(symbolic, engine):
                reason = "ambiguous or contradiction stays unknown"
            elif symbolic.get("status") == "ok":
                reason = "symbolic status ok; v1 table not called"
            else:
                reason = "non-spelling task stays symbolic"
            return self._keep(symbolic, mode, reason)
        if self.v1 is None:
            return self._keep(symbolic, mode, "v1 table is not fitted")
        got = self.v1.answer(engine, task, text)
        if got["output"] == "unknown":
            return self._keep(symbolic, mode, "v1 table also abstained")
        return self._seal(
            got,
            got["output"],
            got["status"],
            list(got.get("trace") or []),
            mode,
            "symbolic abstained; v1 table answered",
        )

    def _reservoir_replace(self, mode: str, task: str, text: str, engine) -> dict:
        symbolic = self._symbolic(task, text, engine)
        if self.reservoir is None:
            return self._keep(symbolic, mode, "reservoir readout is not fitted")
        got = self.reservoir.answer(engine, task, text)
        return self._seal(
            got,
            got["output"],
            got["status"],
            list(got.get("trace") or []),
            mode,
            "readout replaces an unambiguous pronunciation when it emits a string",
        )

    def _reservoir_defer(self, task: str, text: str, engine) -> dict:
        symbolic = self._symbolic(task, text, engine)
        mode = "symbolic+cybernetic_reservoir:defer"
        if self._blocked(symbolic, engine) or symbolic.get("status") == "ok" or task != "spelling-to-sound":
            if self._blocked(symbolic, engine):
                reason = "ambiguous or contradiction stays unknown"
            elif symbolic.get("status") == "ok":
                reason = "symbolic status ok; readout not called"
            else:
                reason = "non-spelling task stays symbolic"
            return self._keep(symbolic, mode, reason)
        if self.reservoir is None:
            return self._keep(symbolic, mode, "reservoir readout is not fitted")
        generated = self.reservoir.generate(task, text)
        if not generated or generated == "unknown":
            return self._keep(symbolic, mode, "readout abstained")
        trace = [item for item in symbolic.get("trace") or [] if item.get("layer") == "letter"]
        for index, token in enumerate(generated.split()):
            trace.append(step("reservoir", f"readout:{index}", token))
        return self._seal(symbolic, generated, "ok", trace, mode, "symbolic abstained; readout answered")

    def _neural(self, mode: str, task: str, text: str, engine) -> dict:
        from pslm.neural.layer import apply_neural

        symbolic = self._symbolic(task, text, engine)
        name = NEURAL_MODES[mode]
        substrate = self.neural.get(name)
        if substrate is None:
            return self._keep(symbolic, mode, "substrate is not fitted")
        got = apply_neural(symbolic, name, substrate=substrate)
        return self._seal(
            got,
            got["output"],
            got["status"],
            list(got.get("trace") or []),
            mode,
            f"{name} re-ranks core candidates only",
        )


def torch_report() -> dict:
    installed = False
    version = ""
    try:
        import torch

        installed = True
        version = str(torch.__version__)
    except Exception:  # noqa: BLE001
        installed = False
    from pslm.hal.backend import detect_backend

    backend = detect_backend("cpu")
    return {
        "backend": backend.name,
        "detail": backend.detail,
        "device": "cpu",
        "fallback": None if backend.name == "torch" else "numpy",
        "installed": installed,
        "version": version,
    }


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def _vm_rss() -> int:
    status = Path("/proc/self/status")
    if not status.exists():
        return 0
    for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def _peak_rss() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss * 1024 if rss < 10**9 else rss


def mode_size(matrix: HybridMatrix, mode: str) -> tuple[int, int]:
    if mode == "meta_router":
        report = matrix.parameter_report()
        return report["learned_parameters"], report["table_bytes"]
    learned, table = matrix._cost(mode)
    return learned, table


def fit_stack_tables(root: Path, heldout: list[dict]):
    """Official stack fits for self-supervised and the headline reservoir.

    This reads held-out and stress only to drop their inputs from the stack
    stream, which is the existing training protocol. It is not the router fit.
    """
    from pslm.reservoir.readout import fit_readout
    from pslm.reservoir.spec import mode_spec
    from pslm.reservoir.substrate import Reservoir
    from pslm.selfsup.corpus import (
        Corpus,
        append_ledger,
        build_samples,
        corpus_sha,
        exclusion_shas,
        load_excluded,
        read_ledger,
        source_file_shas,
        split_reserve,
    )
    from pslm.selfsup.predict import Table
    from pslm.selfsup.session import fit_corpus

    banned = load_excluded(root) | exclusion_shas(heldout)
    samples = [sample for sample in build_samples(root, banned) if sample.input_sha not in banned]
    training, reserve = split_reserve(samples)
    ledger_path = root / "data" / "self_supervised" / "witness_ledger.jsonl"
    provenance_path = root / "data" / "self_supervised" / "provenance.jsonl"

    def _one(kind: str):
        ledger = read_ledger(ledger_path)
        corpus = Corpus(tuple(training), tuple(reserve), ledger)
        corpus.bind_exclusions(banned)
        rotation = 0
        if corpus.ledger:
            rotation = max(int(row.get("rotation", 0)) for row in corpus.ledger) + 1
        witnesses = corpus.draw_witnesses(rotation)
        new_ledger = [row for row in corpus.ledger if int(row.get("rotation", -1)) == rotation]
        append_ledger(ledger_path, new_ledger)
        return corpus, witnesses, rotation

    self_corpus, _witnesses, self_rotation = _one("self_supervised")
    self_result = fit_corpus(self_corpus)
    table = Table(self_result)
    table.result = self_result
    reservoir_corpus, _witnesses, reservoir_rotation = _one("reservoir")
    spec = mode_spec("cybernetic_reservoir")
    substrate = Reservoir.generate(spec)
    model = fit_readout(reservoir_corpus, substrate)
    append_ledger(
        provenance_path,
        [
            {
                "corpus_sha256": corpus_sha(training + reserve),
                "kind": "hybrid_matrix_stack",
                "reserve": len(reserve),
                "reservoir_rotation": reservoir_rotation,
                "reservoir_sha256": substrate.sha256(),
                "self_supervised_rotation": self_rotation,
                "sources": source_file_shas(root),
                "training": len(training),
            }
        ],
    )
    return table, model


def score_matrix(matrix: HybridMatrix, heldout: list[dict], stress: list[dict], repeats: int, stress_engine) -> dict:
    import time

    from pslm.stress.eval import acceptable, first_failure

    items = []
    for item in heldout:
        items.append(
            {
                "gold": item.get("gold", ""),
                "id": item.get("id"),
                "input": item["input"],
                "outputs": {},
                "task": item["task"],
            }
        )
    rows = []
    for mode in MODES:
        per_task = {task: {"correct": 0, "n": 0, "partial": 0.0} for task in TASKS}
        for index, item in enumerate(heldout):
            answer = matrix.answer(mode, item["task"], item["input"])
            output = answer["output"]
            items[index]["outputs"][mode] = output
            if mode == "meta_router":
                items[index]["choice"] = answer["audit"].get("choice")
                items[index]["choice_reason"] = answer["audit"].get("reason")
            task = item["task"]
            if task not in per_task:
                continue
            per_task[task]["n"] += 1
            per_task[task]["partial"] += similarity(output, item["gold"])
            if output == item["gold"]:
                per_task[task]["correct"] += 1
        latencies = []
        tokens = 0
        started = time.perf_counter()
        for _ in range(max(1, repeats)):
            for item in heldout:
                t0 = time.perf_counter()
                output = matrix.answer(mode, item["task"], item["input"])["output"]
                latencies.append((time.perf_counter() - t0) * 1000.0)
                tokens += max(1, len(str(output).split()))
        elapsed = time.perf_counter() - started
        stress_rows = []
        for case in stress:
            answer = matrix.answer(mode, case["task"], case["input"], engine=stress_engine)
            stress_rows.append(
                {
                    "expect": case.get("expect"),
                    "family": case.get("family"),
                    "gold": case.get("gold", ""),
                    "id": case.get("id"),
                    "input": case["input"],
                    "level": case.get("level"),
                    "output": answer["output"],
                    "passed": acceptable(case, answer["output"], answer["status"]),
                    "status": answer["status"],
                    "task": case["task"],
                }
            )
        failure = first_failure(stress_rows) if stress_rows else None
        correct = sum(bucket["correct"] for bucket in per_task.values())
        total = sum(bucket["n"] for bucket in per_task.values())
        partial = sum(bucket["partial"] for bucket in per_task.values())
        learned, table_bytes = mode_size(matrix, mode)
        g2p = per_task["spelling-to-sound"]
        row = {
            "accuracy": (correct / total) if total else None,
            "accuracy_by_task": {
                task: (bucket["correct"] / bucket["n"]) if bucket["n"] else None for task, bucket in per_task.items()
            },
            "fitted_table_bytes": table_bytes,
            "g2p_phoneme_similarity": (g2p["partial"] / g2p["n"]) if g2p["n"] else None,
            "kind": "benchmark",
            "latency_ms_p50": _percentile(latencies, 0.50) if latencies else None,
            "latency_ms_p95": _percentile(latencies, 0.95) if latencies else None,
            "learned_parameters": learned,
            "matrix": True,
            "mode": mode,
            "partial_credit": (partial / total) if total else None,
            "partial_credit_by_task": {
                task: (bucket["partial"] / bucket["n"]) if bucket["n"] else None for task, bucket in per_task.items()
            },
            "peak_rss_bytes": _peak_rss(),
            "policy": POLICIES[mode],
            "stress_first_failure": None
            if failure is None
            else {
                "family": failure.get("family"),
                "id": failure.get("id"),
                "input": failure.get("input"),
                "level": failure.get("level"),
                "output": failure.get("output"),
                "status": failure.get("status"),
            },
            "stress_passed": sum(1 for item in stress_rows if item["passed"]),
            "stress_total": len(stress_rows),
            "tokens": tokens,
            "tokens_per_second": (tokens / elapsed) if elapsed > 0 else None,
            "vm_rss_bytes": _vm_rss(),
        }
        if mode == "meta_router":
            counts: dict[str, int] = {}
            for item in items:
                choice = item.get("choice")
                if choice:
                    counts[choice] = counts.get(choice, 0) + 1
            row["choice_counts"] = counts
            report = matrix.parameter_report()
            row["parameter_components"] = report["components"]
            row["router_own_parameters"] = report["own"]["learned_parameters"]
            row["router_own_table_bytes"] = report["own"]["table_bytes"]
        rows.append(row)
    return {"items": items, "rows": rows}


def _num(value, digits: int = 3) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _failure_text(row: dict) -> str:
    failure = row.get("stress_first_failure")
    passed = row.get("stress_passed")
    total = row.get("stress_total")
    if failure is None:
        return f"{passed}/{total} no failure"
    return (
        f"{passed}/{total} first {failure.get('id')} "
        f"L{failure.get('level')} {failure.get('family')} "
        f"`{failure.get('input')}` -> `{failure.get('output')}`"
    )


def render_benchmark_section(report: dict, meta: dict) -> str:
    rows = report["rows"]
    by_mode = {row["mode"]: row for row in rows}
    symbolic = by_mode["symbolic"]
    reservoir = by_mode["cybernetic_reservoir"]
    router = by_mode["meta_router"]
    torch_info = meta["torch"]
    if torch_info.get("installed"):
        torch_line = (
            f"Torch {torch_info.get('version')} is installed. "
            f"Neural matmul backend `{torch_info.get('backend')}` on CPU. "
            "The NumPy fallback was not used."
        )
    else:
        torch_line = (
            "Torch is not installed. Neural matmul used the NumPy fallback "
            f"(`{torch_info.get('backend')}`, `{torch_info.get('detail')}`). "
            "The tiny transformer returned unknown."
        )
    exact = router.get("accuracy")
    if exact is None:
        claim = "The meta-router produced no accuracy."
    elif exact > 0.852:
        claim = f"The meta-router beats 0.852 exact. This run measured exact {_num(exact)}."
    elif exact == 0.852:
        claim = f"The meta-router ties 0.852 exact (partial {_num(router.get('partial_credit'))})."
    else:
        claim = (
            "The meta-router does not beat 0.852 exact. "
            f"This run measured exact {_num(exact)} and partial {_num(router.get('partial_credit'))}."
        )
    reservoir_exact = reservoir.get("accuracy")
    if reservoir_exact is None or symbolic.get("accuracy") is None:
        reservoir_claim = "Reservoir and symbolic were not both scored."
    elif reservoir_exact > symbolic["accuracy"]:
        reservoir_claim = (
            f"The reservoir core beats symbolic exact ({_num(reservoir_exact)} vs {_num(symbolic['accuracy'])})."
        )
    elif reservoir_exact == symbolic["accuracy"]:
        reservoir_claim = (
            f"The reservoir core ties symbolic exact at {_num(reservoir_exact)} "
            f"(partial {_num(reservoir.get('partial_credit'))} vs {_num(symbolic.get('partial_credit'))})."
        )
    else:
        reservoir_claim = (
            "The reservoir core loses to the symbolic core on exact accuracy "
            f"({_num(reservoir_exact)} vs {_num(symbolic['accuracy'])}). "
            f"Partial credit is {_num(reservoir.get('partial_credit'))} vs {_num(symbolic.get('partial_credit'))}."
        )
    lines = [
        "",
        f"## {meta['utc']} hybridization matrix",
        "",
        f"CPU `{meta['cpu_model']}` on `{meta['machine']}` ({meta['device_tag']}). CPU only. {torch_line}",
        "One process scored every matrix mode after a single fit, so `peak RSS` is the process high-water mark and is monotonic. `VmRSS` is the resident set after that mode's timed pass.",
        "Held-out v2 exact match and token partial credit. Stress is the frozen stress file, scored with the correction fixture.",
        reservoir_claim + " " + claim,
        "Naive field baselines, still runnable: `mlp`, `tiny_transformer`, `cybernetic_v1`. "
        f"MLP exact {_num(by_mode['mlp'].get('accuracy'))}, "
        f"tiny transformer exact {_num(by_mode['tiny_transformer'].get('accuracy'))}, "
        f"cybernetic_v1 exact {_num(by_mode['cybernetic_v1'].get('accuracy'))}.",
        "",
        "Router choices on held-out v2: "
        + ", ".join(f"{name} {count}" for name, count in sorted((router.get("choice_counts") or {}).items())),
        "",
        "| mode | exact | partial | spelling | composition | phrasebook | ontology | stress | p50 ms | p95 ms | tok/s | learned | table bytes | peak RSS | VmRSS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        by = row.get("accuracy_by_task") or {}
        lines.append(
            "| {mode} | {exact} | {partial} | {s} | {w} | {p} | {o} | {stress} | {p50} | {p95} | {tps} | {learned} | {table} | {peak} | {vm} |".format(
                mode=row["mode"],
                exact=_num(row.get("accuracy")),
                partial=_num(row.get("partial_credit")),
                s=_num(by.get("spelling-to-sound")),
                w=_num(by.get("word-composition")),
                p=_num(by.get("phrasebook")),
                o=_num(by.get("ontology")),
                stress=_failure_text(row).replace("|", "/"),
                p50=_num(row.get("latency_ms_p50")),
                p95=_num(row.get("latency_ms_p95")),
                tps=_num(row.get("tokens_per_second"), 1),
                learned=row.get("learned_parameters", ""),
                table=row.get("fitted_table_bytes", ""),
                peak=row.get("peak_rss_bytes", ""),
                vm=row.get("vm_rss_bytes", ""),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _best_mode(rows: list[dict]) -> dict:
    def key(row: dict):
        exact = row.get("accuracy")
        partial = row.get("partial_credit")
        return (
            -(exact if exact is not None else -1),
            -(partial if partial is not None else -1),
            row.get("learned_parameters") or 0,
            row.get("fitted_table_bytes") or 0,
            row["mode"],
        )

    return sorted(rows, key=key)[0]


def render_usage(report: dict) -> str:
    rows = report["rows"]
    items = report["items"]
    by_mode = {row["mode"]: row for row in rows}
    best = _best_mode(rows)
    lines = [
        "# Hybrid usage",
        "",
        "Every mode stays available. This page recommends a default from the held-out v2 run recorded in `benchmarks/results.jsonl`. It does not turn modes off.",
        "",
        "## What the field ships",
        "",
        "The naive explicitly structured discrete baselines are still the reference implementation:",
        "",
    ]
    for mode in FIELD_BASELINES:
        row = by_mode[mode]
        lines.append(
            f"- `{mode}`: exact {_num(row.get('accuracy'))}, partial {_num(row.get('partial_credit'))}. {POLICIES[mode]}"
        )
    lines.extend(
        [
            "",
            "These three do not become the default just because they are familiar. On this run they are behind the symbolic core on exact match. They remain callable.",
            "",
            "## Headline",
            "",
            f"`{HEADLINE}` is the reservoir core. {POLICIES[HEADLINE]}",
            "",
            (
                f"Held-out v2 exact {_num(by_mode[HEADLINE].get('accuracy'))}, "
                f"partial {_num(by_mode[HEADLINE].get('partial_credit'))}. "
                f"Symbolic exact {_num(by_mode['symbolic'].get('accuracy'))}, "
                f"partial {_num(by_mode['symbolic'].get('partial_credit'))}. "
                f"Meta-router exact {_num(by_mode['meta_router'].get('accuracy'))}, "
                f"partial {_num(by_mode['meta_router'].get('partial_credit'))}."
            ),
            "",
            "## Default",
            "",
            (
                f"The default on this measurement is `{best['mode']}` "
                f"(exact {_num(best.get('accuracy'))}, partial {_num(best.get('partial_credit'))}, "
                f"learned parameters {best.get('learned_parameters')}). "
                "Ties break toward fewer learned parameters, then fewer table bytes, then the mode name."
            ),
            "",
            "## Modes",
            "",
        ]
    )
    for row in rows:
        mode = row["mode"]
        by = row.get("accuracy_by_task") or {}
        ranked_tasks = sorted(
            TASKS,
            key=lambda task: (-(by.get(task) if by.get(task) is not None else -1), task),
        )
        best_task = ranked_tasks[0]
        wins = []
        losses = []
        for item in items:
            output = item["outputs"].get(mode)
            mine = output == item["gold"]
            others = [
                other
                for other in MODES
                if other != mode and item["outputs"].get(other) == item["gold"] and not mine
            ]
            if mine and any(item["outputs"].get(other) != item["gold"] for other in MODES if other != mode):
                if len(wins) < 3:
                    beaten = [other for other in MODES if other != mode and item["outputs"].get(other) != item["gold"]]
                    wins.append(f"`{item['id']}` ({item['task']})")
            if others and len(losses) < 3:
                losses.append(f"`{item['id']}` ({item['task']}) goes to `{others[0]}`")
        lines.append(f"### `{mode}`")
        lines.append("")
        lines.append(POLICIES[mode])
        lines.append("")
        lines.append(
            f"Held-out exact {_num(row.get('accuracy'))}, partial {_num(row.get('partial_credit'))}. "
            f"Best task family on exact rate: {best_task} ({_num(by.get(best_task))}). "
            f"Stress: {_failure_text(row)}."
        )
        if wins:
            lines.append("Items this mode gets right while another mode misses: " + ", ".join(wins) + ".")
        else:
            lines.append("No held-out item is uniquely recovered by this mode in the recorded outputs.")
        if losses:
            lines.append("Edge cases where another mode wins: " + "; ".join(losses) + ".")
        else:
            lines.append("No recorded held-out miss of this mode was an exact hit for a different mode.")
        lines.append("")
    lines.append("Router choice counts on held-out v2: " + json.dumps(by_mode["meta_router"].get("choice_counts") or {}, sort_keys=True) + ".")
    lines.append("")
    return "\n".join(lines)


def run_append(root: Path, repeats: int, device_tag: str) -> list[dict]:
    import os
    import platform
    import subprocess
    from datetime import datetime, timezone

    from pslm.bench.run import load_jsonl
    from pslm.core.cybernetic import artifact_path, load_training_rows
    from pslm.core.engine import Engine
    from pslm.stress.eval import fixture_engine

    heldout = load_jsonl(root / "data" / "heldout" / "heldout_v2.jsonl")
    train = load_jsonl(root / "data" / "train" / "train_v2.jsonl")
    stress = load_jsonl(root / "data" / "stress" / "stress.jsonl")
    excluded = {_row_key(row) for row in heldout + stress}
    filtered = [row for row in train if _row_key(row) not in excluded]
    table, reservoir_model = fit_stack_tables(root, heldout)
    engine = Engine(root / "data" / "stack")
    matrix = HybridMatrix(engine)
    view = EvaluationView([dict(row) for row in heldout + stress])
    matrix.fit(
        filtered,
        view,
        v1_rows=load_training_rows(),
        v1_budget=32,
        v1_artifact=artifact_path(),
        reservoir_model=reservoir_model,
        self_supervised=table,
        excluded_keys=excluded,
    )
    if view.fit_accesses != 0:
        raise RuntimeError("router fit read held-out or stress")
    stress_engine, _fixture = fixture_engine(root / "data" / "stack")
    report = score_matrix(matrix, heldout, stress, repeats, stress_engine)
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    cpu_model = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    torch_info = torch_report()
    for row in report["rows"]:
        row["commit"] = commit
        row["cpu_only"] = True
        row["hardware"] = {
            "cpu_model": cpu_model,
            "device_tag": device_tag,
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        }
        row["heldout_version"] = "v2"
        row["torch"] = torch_info
        row["utc"] = utc
    results = root / "benchmarks" / "results.jsonl"
    with results.open("a", encoding="utf-8") as handle:
        for row in report["rows"]:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    section = render_benchmark_section(
        report,
        {
            "cpu_model": cpu_model,
            "device_tag": device_tag,
            "machine": platform.machine(),
            "torch": torch_info,
            "utc": utc,
        },
    )
    bench = root / "BENCHMARKS.md"
    existing = bench.read_text(encoding="utf-8")
    if not existing.endswith("\n"):
        existing += "\n"
    bench.write_text(existing + section, encoding="utf-8")
    usage = render_usage(report)
    (root / "docs" / "HYBRID_USAGE.md").write_text(usage, encoding="utf-8")
    os.environ["PSLM_HYBRID_APPEND_UTC"] = utc
    return report["rows"]


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--device-tag", default=os.environ.get("PSLM_DEVICE_TAG", "x86-cpu"))
    args = parser.parse_args(argv)
    if not args.append:
        parser.error("pass --append")
    root = Path(__file__).resolve().parents[1]
    rows = run_append(root, args.repeats, args.device_tag)
    for row in rows:
        print(f"{row['mode']}\texact={row.get('accuracy')}\tpartial={row.get('partial_credit')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
