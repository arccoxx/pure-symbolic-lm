"""Self-modeling letter-to-sound core.

The rule table is data: each NRL rule carries priority, an enabled bit, and
guards drawn from a finite catalog. For every fitting item the self-model
predicts the pronunciation and the live table produces the actual one. The
fitting signal is the token edit distance from that actual string to gold, a
non-negative integer. A candidate (reorder, enable/disable, or one catalog
guard) is kept only when that integer strictly falls. Each kept change is
appended to the audit. The search stops when an epoch accepts nothing and the
self-model matches the live table on the probe, or when the step budget is
spent (status ``budget_exhausted``).

Accepted changes cannot exceed the starting residual, so the search halts.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from pslm.core.letters import graphemes
from pslm.core.phonemes import RULE_RE, _phonemes, _subst
from pslm.core.trace import result, step

GUARD_CATALOG = (
    {"id": "left_word_initial", "side": "left", "atom": " "},
    {"id": "left_vowel", "side": "left", "atom": "#"},
    {"id": "left_consonant", "side": "left", "atom": "^"},
    {"id": "right_word_final", "side": "right", "atom": " "},
    {"id": "right_vowel", "side": "right", "atom": "#"},
    {"id": "right_consonant", "side": "right", "atom": "^"},
)
GUARD_BY_ID = {guard["id"]: guard for guard in GUARD_CATALOG}
OPS = ("demote", "promote", "disable", "enable", "guard")


def artifact_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "cybernetic" / "tables.jsonl"


def training_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "train" / "cybernetic_train.jsonl"


def load_training_rows(path: Path | None = None) -> list[dict]:
    """Rows for fitting. This reader opens only the training split."""
    src = Path(path) if path else training_path()
    rows = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if line:
            rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> list[str]:
    if text in {"unknown", "contradiction"} or not str(text).split():
        return [text if text else "unknown"]
    return str(text).split()


def _edit_distance(hyp: list[str], ref: list[str]) -> list[list[int]]:
    width = len(ref) + 1
    previous = list(range(width))
    rows = [previous]
    for i, item in enumerate(hyp, 1):
        current = [i]
        for j, other in enumerate(ref, 1):
            substitute = previous[j - 1] + (item != other)
            delete_ref = current[-1] + 1
            delete_hyp = previous[j] + 1
            current.append(min(substitute, delete_ref, delete_hyp))
        rows.append(current)
        previous = current
    return rows


def residual_magnitude(hyp: str, ref: str) -> int:
    return _edit_distance(tokenize(hyp), tokenize(ref))[-1][-1]


def align_tokens(hyp: list[str], ref: list[str], rule_ids: list[str] | None = None) -> list[dict]:
    """Optimal alignment. Signs: substitution +1, insertion +1, deletion -1."""
    rules = list(rule_ids or [])
    if len(rules) < len(hyp):
        rules.extend([None] * (len(hyp) - len(rules)))
    table = _edit_distance(hyp, ref)
    ops: list[dict] = []
    i = len(hyp)
    j = len(ref)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and table[i][j] == table[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]):
            same = hyp[i - 1] == ref[j - 1]
            ops.append(
                {
                    "hyp": hyp[i - 1],
                    "kind": "eq" if same else "sub",
                    "ref": ref[j - 1],
                    "rule_id": rules[i - 1],
                    "sign": 0 if same else 1,
                }
            )
            i -= 1
            j -= 1
            continue
        if j > 0 and table[i][j] == table[i][j - 1] + 1:
            if i > 0:
                blamed = rules[i - 1]
            elif rules:
                blamed = rules[0]
            else:
                blamed = "nrl:gap"
            ops.append(
                {"hyp": None, "kind": "del", "ref": ref[j - 1], "rule_id": blamed, "sign": -1}
            )
            j -= 1
            continue
        if i > 0 and table[i][j] == table[i - 1][j] + 1:
            ops.append(
                {
                    "hyp": hyp[i - 1],
                    "kind": "ins",
                    "ref": None,
                    "rule_id": rules[i - 1],
                    "sign": 1,
                }
            )
            i -= 1
            continue
        if i > 0 and j > 0:
            ops.append(
                {
                    "hyp": hyp[i - 1],
                    "kind": "sub",
                    "ref": ref[j - 1],
                    "rule_id": rules[i - 1],
                    "sign": 1,
                }
            )
            i -= 1
            j -= 1
        elif j > 0:
            ops.append({"hyp": None, "kind": "del", "ref": ref[j - 1], "rule_id": "nrl:gap", "sign": -1})
            j -= 1
        else:
            ops.append(
                {"hyp": hyp[i - 1], "kind": "ins", "ref": None, "rule_id": rules[i - 1], "sign": 1}
            )
            i -= 1
    ops.reverse()
    return ops


def normalize_spelling(text: str) -> str:
    normalized = " " + text.upper() + " "
    normalized = re.sub(r"([^A-Z ]+)", r" \1 ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    if not normalized.startswith(" "):
        normalized = " " + normalized
    if not normalized.endswith(" "):
        normalized = normalized + " "
    return normalized


@dataclass
class ReifiedRule:
    id: str
    raw: str
    group: str
    index: int
    left_src: str
    match: str
    right_src: str
    phon: str
    priority: int
    enabled: bool = True
    guards: tuple[str, ...] = ()
    left_re: re.Pattern[str] | None = field(default=None, repr=False)
    right_re: re.Pattern[str] | None = field(default=None, repr=False)

    def compile(self) -> None:
        left = self.left_src
        right = self.right_src
        for guard_id in self.guards:
            guard = GUARD_BY_ID[guard_id]
            if guard["side"] == "left":
                left = left + guard["atom"]
            else:
                right = guard["atom"] + right
        self.left_re = re.compile(_subst(left) + r"$")
        self.right_re = re.compile("^" + re.escape(self.match) + _subst(right))

    @property
    def n(self) -> int:
        return len(self.match)


@dataclass
class Run:
    output: str
    status: str
    trace: list
    emissions: list
    token_rules: list


def _public(rule: ReifiedRule) -> dict:
    return {
        "enabled": rule.enabled,
        "group": rule.group,
        "guards": list(rule.guards),
        "id": rule.id,
        "index": rule.index,
        "left_src": rule.left_src,
        "match": rule.match,
        "phon": rule.phon,
        "priority": rule.priority,
        "raw": rule.raw,
        "right_src": rule.right_src,
    }


def _compile_table(table: dict) -> list[ReifiedRule]:
    compiled: list[ReifiedRule] = []
    priority = 0
    for group in sorted(table.keys(), key=lambda key: (-len(key), key)):
        for index, line in enumerate(table[group]):
            raw = str(line).strip()
            match = RULE_RE.match(raw)
            if not match:
                continue
            left, current, right, produced = match.groups()
            rule = ReifiedRule(
                id=f"nrl:{group}:{index}",
                raw=raw,
                group=group,
                index=index,
                left_src=left,
                match=current,
                right_src=right,
                phon=_phonemes(produced),
                priority=priority,
            )
            rule.compile()
            compiled.append(rule)
            priority += 1
    compiled.sort(key=lambda rule: (rule.priority, rule.id))
    return compiled


class CyberneticCore:
    def __init__(self, rules: list[ReifiedRule], engine=None):
        self.rules = list(rules)
        self.by_id = {rule.id: rule for rule in self.rules}
        self.engine = engine
        self._generation = 0
        self._shadow_gen = -1
        self._shadow_obj: CyberneticCore | None = None
        self._resort()

    @classmethod
    def from_table(cls, table: dict, engine=None) -> CyberneticCore:
        return cls(_compile_table(table), engine=engine)

    @classmethod
    def from_stack(cls, root: Path, engine=None) -> CyberneticCore:
        table = json.loads((Path(root) / "nrl_rules.json").read_text(encoding="utf-8"))
        return cls.from_table(table, engine=engine)

    @classmethod
    def from_model(cls, model: dict, engine=None) -> CyberneticCore:
        rules = []
        for row in model["rules"]:
            rule = ReifiedRule(
                id=row["id"],
                raw=row["raw"],
                group=row["group"],
                index=int(row["index"]),
                left_src=row["left_src"],
                match=row["match"],
                right_src=row["right_src"],
                phon=row["phon"],
                priority=int(row["priority"]),
                enabled=bool(row["enabled"]),
                guards=tuple(row.get("guards") or ()),
            )
            rule.compile()
            rules.append(rule)
        return cls(rules, engine=engine)

    def learned_parameters(self) -> int:
        return 0

    def _resort(self) -> None:
        self.rules.sort(key=lambda rule: (rule.priority, rule.id))

    def _touch(self) -> None:
        self._generation += 1

    def to_model(self) -> dict:
        rules = [_public(rule) for rule in sorted(self.rules, key=lambda rule: rule.id)]
        return {"rules": rules}

    def inspect(self) -> list[dict]:
        return self.to_model()["rules"]

    def rules_blob(self) -> str:
        return json.dumps(self.to_model()["rules"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def table_sha256(self) -> str:
        return hashlib.sha256(self.rules_blob().encode("utf-8")).hexdigest()

    def add_guard(self, rule_id: str, guard_id: str) -> None:
        if guard_id not in GUARD_BY_ID:
            raise ValueError(guard_id)
        rule = self.by_id[rule_id]
        if guard_id in rule.guards:
            return
        rule.guards = rule.guards + (guard_id,)
        rule.compile()
        self._touch()

    def _matching(self, normalized: str, index: int) -> list[ReifiedRule]:
        prefix = normalized[:index]
        rest = normalized[index:]
        found = []
        for rule in self.rules:
            if not rule.enabled:
                continue
            if rule.left_re.search(prefix) and rule.right_re.search(rest):
                found.append(rule)
        return found

    def _run(self, text: str) -> Run:
        normalized = normalize_spelling(text)
        index = 1
        pieces: list[str] = []
        traces: list[dict] = []
        emissions: list[dict] = []
        token_rules: list[str] = []
        missed = False
        while index < len(normalized):
            if normalized[index] == " ":
                index += 1
                continue
            matches = self._matching(normalized, index)
            if not matches:
                missed = True
                traces.append(step("phoneme", "nrl:no-rule", normalized[index]))
                emissions.append({"alternatives": [], "rule_id": "nrl:no-rule", "tokens": []})
                index += 1
                continue
            chosen = matches[0]
            phon_tokens = chosen.phon.split() if chosen.phon else []
            if chosen.phon:
                pieces.append(chosen.phon)
            for _token in phon_tokens:
                token_rules.append(chosen.id)
            traces.append(step("phoneme", chosen.id, chosen.raw))
            emissions.append(
                {
                    "alternatives": [item.id for item in matches[1:]],
                    "rule_id": chosen.id,
                    "tokens": phon_tokens,
                }
            )
            index += chosen.n
        output = " ".join(pieces).strip()
        status = "unknown" if missed or not output else "ok"
        if not output:
            output = "unknown"
            if not token_rules:
                token_rules = ["nrl:unknown"]
        return Run(output, status, traces, emissions, token_rules)

    def _shadow(self) -> CyberneticCore:
        if self._shadow_obj is None or self._shadow_gen != self._generation:
            self._shadow_obj = CyberneticCore.from_model(self.to_model(), engine=self.engine)
            self._shadow_gen = self._generation
        return self._shadow_obj

    def actual(self, text: str) -> Run:
        return self._run(text)

    def predict(self, text: str) -> Run:
        return self._shadow()._run(text)

    def answer(self, engine, task: str, text: str) -> dict:
        if task != "spelling-to-sound":
            return engine.answer(task, text)
        readings = engine.homographs.get(text.strip().lower())
        if readings and len(readings) >= 2:
            return engine.answer(task, text)
        run = self.actual(text)
        candidates = [run.output] if run.status == "ok" else []
        if run.output == "unknown" and "unknown" not in candidates:
            candidates.append("unknown")
        payload = result(task, text, run.output, run.status, graphemes(text) + run.trace)
        payload["candidates"] = candidates
        return payload

    def _output_for(self, row: dict) -> str:
        if row["task"] == "spelling-to-sound":
            # Every fitting item is predicted from the reified table and then run live.
            # The integer decision uses the live string against gold.
            self.predict(row["input"])
            return self.actual(row["input"]).output
        if self.engine is None:
            return "unknown"
        return self.engine.answer(row["task"], row["input"])["output"]

    def _residual(self, rows: list[dict]) -> int:
        total = 0
        for row in rows:
            total += residual_magnitude(self._output_for(row), row["gold"])
        return total

    def _consistent(self, rows: list[dict]) -> bool:
        for row in rows:
            if row["task"] != "spelling-to-sound":
                continue
            if self.predict(row["input"]).output != self.actual(row["input"]).output:
                return False
        return True

    def _candidates(self, rows: list[dict]) -> list[dict]:
        cost: dict[str, int] = {}
        alternatives: set[str] = set()
        for row in rows:
            if row["task"] != "spelling-to-sound":
                continue
            run = self.actual(row["input"])
            hyp = tokenize(run.output)
            ops = align_tokens(hyp, tokenize(row["gold"]), run.token_rules)
            blamed = set()
            for op in ops:
                if op["kind"] == "eq" or op["sign"] == 0:
                    continue
                rule_id = op.get("rule_id")
                if not rule_id:
                    continue
                cost[rule_id] = cost.get(rule_id, 0) + abs(int(op["sign"]))
                blamed.add(rule_id)
            for emission in run.emissions:
                if emission["rule_id"] in blamed:
                    alternatives.update(emission.get("alternatives") or [])
        found: list[dict] = []
        seen = set()

        def push(op: str, rule_id: str, guard: str | None = None) -> None:
            if rule_id not in self.by_id:
                return
            key = (op, rule_id, guard)
            if key in seen:
                return
            seen.add(key)
            found.append({"guard": guard, "op": op, "rule_id": rule_id})

        for rule_id, _score in sorted(cost.items(), key=lambda item: (-item[1], item[0])):
            rule = self.by_id.get(rule_id)
            if rule is None:
                continue
            if rule.enabled:
                push("disable", rule_id)
            else:
                push("enable", rule_id)
            push("demote", rule_id)
            for guard in GUARD_CATALOG:
                if guard["id"] not in rule.guards:
                    push("guard", rule_id, guard["id"])
        for rule_id in sorted(alternatives):
            push("promote", rule_id)
        return found

    def _state(self, rule: ReifiedRule) -> dict:
        return {"enabled": rule.enabled, "guards": list(rule.guards), "priority": rule.priority}

    def _snap(self, rule: ReifiedRule):
        return (rule, rule.priority, rule.enabled, rule.guards)

    def _apply(self, cand: dict):
        rule = self.by_id[cand["rule_id"]]
        op = cand["op"]
        if op == "demote":
            index = self.rules.index(rule)
            if index + 1 >= len(self.rules):
                return None
            other = self.rules[index + 1]
            snaps = [self._snap(rule), self._snap(other)]
            rule.priority, other.priority = other.priority, rule.priority
            self._resort()
            self._touch()
            return snaps
        if op == "promote":
            index = self.rules.index(rule)
            if index == 0:
                return None
            other = self.rules[index - 1]
            snaps = [self._snap(rule), self._snap(other)]
            rule.priority, other.priority = other.priority, rule.priority
            self._resort()
            self._touch()
            return snaps
        if op == "disable":
            if not rule.enabled:
                return None
            snaps = [self._snap(rule)]
            rule.enabled = False
            self._touch()
            return snaps
        if op == "enable":
            if rule.enabled:
                return None
            snaps = [self._snap(rule)]
            rule.enabled = True
            self._touch()
            return snaps
        if op == "guard":
            guard_id = cand["guard"]
            if guard_id not in GUARD_BY_ID:
                raise ValueError(guard_id)
            if guard_id in rule.guards:
                return None
            snaps = [self._snap(rule)]
            rule.guards = rule.guards + (guard_id,)
            rule.compile()
            self._touch()
            return snaps
        raise ValueError(op)

    def _revert(self, snaps) -> None:
        for rule, priority, enabled, guards in snaps:
            recompile = guards != rule.guards
            rule.priority = priority
            rule.enabled = enabled
            rule.guards = guards
            if recompile:
                rule.compile()
        self._resort()
        self._touch()

    def fit(self, rows: list[dict], budget: int = 32, probe: list[dict] | None = None, artifact: Path | None = None) -> dict:
        rows = list(rows)
        probe_rows = list(rows if probe is None else probe)
        residual_before = self._residual(rows)
        audit: list[dict] = []
        steps = 0
        status = "budget_exhausted"
        table_unchanged = False
        if budget <= 0:
            return self._finish(
                rows, residual_before, audit, steps, status, table_unchanged, probe_rows, artifact
            )
        while steps < budget:
            candidates = self._candidates(rows)
            accepted = False
            finished_epoch = True
            for cand in candidates:
                if steps >= budget:
                    finished_epoch = False
                    break
                snaps = self._apply(cand)
                if snaps is None:
                    continue
                steps += 1
                rule = self.by_id[cand["rule_id"]]
                primary_snap = next(item for item in snaps if item[0].id == cand["rule_id"])
                before_state = {
                    "enabled": primary_snap[2],
                    "guards": list(primary_snap[3]),
                    "priority": primary_snap[1],
                }
                after_residual = self._residual(rows)
                if after_residual < residual_before:
                    audit.append(
                        {
                            "after": self._state(rule),
                            "before": before_state,
                            "op": cand["op"],
                            "residual_after": after_residual,
                            "residual_before": residual_before,
                            "residual_delta": after_residual - residual_before,
                            "rule_id": cand["rule_id"],
                        }
                    )
                    residual_before = after_residual
                    accepted = True
                    break
                self._revert(snaps)
            if not finished_epoch:
                status = "budget_exhausted"
                table_unchanged = False
                break
            if not accepted:
                status = "fixed_point" if self._consistent(probe_rows) else "budget_exhausted"
                table_unchanged = True
                break
        else:
            status = "budget_exhausted"
            table_unchanged = False
        return self._finish(rows, residual_before, audit, steps, status, table_unchanged, probe_rows, artifact)

    def _finish(
        self,
        rows,
        residual_after,
        audit,
        steps,
        status,
        table_unchanged,
        probe_rows,
        artifact,
    ) -> dict:
        start = audit[0]["residual_before"] if audit else residual_after
        end = audit[-1]["residual_after"] if audit else residual_after
        blob = self.rules_blob()
        report = {
            "adjustment_count": len(audit),
            "audit": audit,
            "fitted_table_bytes": len(blob.encode("utf-8")),
            "learned_parameters": 0,
            "probe_consistent": self._consistent(probe_rows),
            "residual_after": end,
            "residual_before": start,
            "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            "status": status,
            "steps": steps,
            "table_unchanged": table_unchanged,
        }
        if artifact is not None:
            record = {
                "adjustment_count": report["adjustment_count"],
                "audit": audit,
                "learned_parameters": 0,
                "residual_after": report["residual_after"],
                "residual_before": report["residual_before"],
                "rules": json.loads(blob),
                "sha256": report["sha256"],
                "status": status,
                "steps": steps,
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            path = Path(artifact)
            path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return report


_CACHE: dict = {"stamp": None, "core": None}


def latest_fitted() -> CyberneticCore | None:
    path = artifact_path()
    if not path.exists():
        return None
    stat = path.stat()
    stamp = (stat.st_mtime_ns, stat.st_size)
    if _CACHE["stamp"] == stamp and _CACHE["core"] is not None:
        return _CACHE["core"]
    last = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            last = json.loads(line)
    if not last or "rules" not in last:
        return None
    core = CyberneticCore.from_model({"rules": last["rules"]})
    _CACHE["stamp"] = stamp
    _CACHE["core"] = core
    return core


def apply_cybernetic(core_result: dict, task: str, text: str, engine) -> dict:
    fitted = latest_fitted()
    if fitted is None:
        return core_result
    return fitted.answer(engine, task, text)


# Runnable alias for this core. Historical benchmark rows keep the mode
# label "cybernetic". `cybernetic_v1` names the same class and the same scorer.
CyberneticV1 = CyberneticCore
