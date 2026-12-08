"""Count definitional copulas. This module does not download a corpus."""

from __future__ import annotations

import re

# "X is a Y" / "X is an Y" / "X is the Y".
COPULA = re.compile(
    r"(?i)\b([a-z][a-z]+(?:[ '-][a-z]+){0,3}) is (?:an?|the) ([a-z][a-z]+(?:[ '-][a-z]+){0,4})\b"
)


def definitional_triples(text: str, vocabulary: set[str] | None = None) -> list[dict]:
    """Triples whose subject, after casefold, is in `vocabulary` when one is given."""
    found = []
    for match in COPULA.finditer(text):
        subject = " ".join(match.group(1).casefold().split())
        obj = " ".join(match.group(2).casefold().split())
        if vocabulary is not None and subject not in vocabulary:
            continue
        found.append(
            {
                "object": obj,
                "provenance": f"{match.start()}:{match.end()}",
                "subject": subject,
            }
        )
    return found


def project_top5k(articles: int, triples: int, population: int = 5000) -> dict:
    """Scale a sample of headword articles up to `population` headwords."""
    if articles <= 0:
        return {"edges_per_article": 0.0, "projected_edges": 0, "sample_articles": 0, "sample_triples": triples}
    rate = triples / articles
    return {
        "edges_per_article": rate,
        "projected_edges": int(round(rate * population)),
        "sample_articles": articles,
        "sample_triples": triples,
    }
