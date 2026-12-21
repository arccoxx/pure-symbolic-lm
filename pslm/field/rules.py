"""Symbolic rule tables are fields on a finite set of rule ids.

The first-match step that turns those scores into a rule id is the
discontinuous decision stage, not a modulus.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from pslm.core.phonemes import RuleSet
from pslm.field.decide import Decision, decide
from pslm.field.field import Field, discrete_field


def nrl_rule_field(rule_set: RuleSet) -> Field:
    """Map each NRL rule id to its index in match order. Exact and discrete."""
    mapping = {rule["id"]: Fraction(index) for index, rule in enumerate(rule_set.rules)}
    return discrete_field(
        "nrl-rules",
        mapping,
        certificate={"kind": "rule-table", "rules": len(mapping), "source": "pslm.core.phonemes.RuleSet"},
    )


def first_span_decision(rule_set: RuleSet, text: str, precision: int = 4) -> Decision:
    """Score the rules that match the first consumable span. Lower index, higher score.

    Indices differ by at least 1, so a non-empty match list has margin at least 1.
    With a positive error bound below 1 the decision is the same rule
    ``matching`` returns first. An empty match list is ``unknown``.
    """
    normalized = rule_set.normalize(text)
    index = 1
    while index < len(normalized) and normalized[index] == " ":
        index += 1
    matches = rule_set.matching(normalized, index) if index < len(normalized) else []
    index_of = {rule["id"]: position for position, rule in enumerate(rule_set.rules)}
    scores = tuple((rule["id"], -Fraction(index_of[rule["id"]])) for rule in matches)
    return decide(scores, precision)


def load_nrl_field(stack: Path) -> Field:
    return nrl_rule_field(RuleSet.load(Path(stack) / "nrl_rules.json"))
