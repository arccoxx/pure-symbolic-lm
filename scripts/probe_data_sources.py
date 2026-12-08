#!/usr/bin/env python3
"""Measure small samples. Does not save article text or dumps."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

from pslm.sources.copula import definitional_triples, project_top5k

ROOT = Path(__file__).resolve().parents[1]
WORDS = ["dog", "cat", "water", "house", "book", "tree", "music", "river", "horse", "city", "king", "school"]
AGENT = {"User-Agent": "pslm-source-probe/0.1 (research sample; no bulk ingest)"}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers=AGENT)
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read()


def wiki_query(host: str, titles: list[str]) -> dict:
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "explaintext": "1",
            "exintro": "1",
            "format": "json",
            "pllimit": "50",
            "prop": "extracts|links",
            "redirects": "1",
            "titles": "|".join(titles),
        }
    )
    return json.loads(fetch(f"https://{host}/w/api.php?{query}"))


def rights(host: str) -> dict:
    return json.loads(fetch(f"https://{host}/w/api.php?action=query&meta=siteinfo&siprop=rightsinfo&format=json"))


def title_key(title: str) -> str:
    return title.casefold().replace("_", " ")


def summarize_wiki(payload: dict, vocabulary: set[str]) -> dict:
    pages = payload.get("query", {}).get("pages", {})
    articles = 0
    triples = []
    link_hits = 0
    links = 0
    chars = 0
    for page in pages.values():
        if "missing" in page:
            continue
        articles += 1
        extract = page.get("extract") or ""
        chars += len(extract)
        triples.extend(definitional_triples(extract, vocabulary))
        for link in page.get("links") or []:
            links += 1
            if title_key(link.get("title", "")) in vocabulary:
                link_hits += 1
    return {
        "articles": articles,
        "extract_chars": chars,
        "links_seen": links,
        "links_to_top5k_titles": link_hits,
        "triples": len(triples),
        "triple_projection": project_top5k(articles, len(triples)),
        "link_projection": project_top5k(articles, link_hits),
    }


def wiktionary_sample(words: list[str]) -> dict:
    etymology = 0
    pronunciation = 0
    pages = 0
    for word in words:
        query = urllib.parse.urlencode({"action": "parse", "format": "json", "page": word, "prop": "wikitext"})
        try:
            payload = json.loads(fetch(f"https://en.wiktionary.org/w/api.php?{query}"))
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc), "pages": pages}
        text = payload.get("parse", {}).get("wikitext", "")
        if isinstance(text, dict):
            text = text.get("*", "")
        if not text:
            continue
        pages += 1
        if "Etymology" in text:
            etymology += 1
        if "Pronunciation" in text or "IPA" in text:
            pronunciation += 1
    return {
        "etymology_pages": etymology,
        "pages": pages,
        "pronunciation_pages": pronunciation,
        "projection": project_top5k(pages, pronunciation),
    }


def common_crawl_note() -> dict:
    try:
        indexes = json.loads(fetch("https://index.commoncrawl.org/collinfo.json"))
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    latest = indexes[0]["cdx-api"] if indexes else ""
    sample = {"indexes_listed": len(indexes), "latest_cdx": latest}
    if not latest:
        return sample
    # One known URL, to confirm the index answers. Not a bulk fetch.
    query = urllib.parse.urlencode({"output": "json", "url": "https://en.wikipedia.org/wiki/Dog"})
    try:
        body = fetch(f"{latest}?{query}").decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        sample["lookup_error"] = str(exc)
        return sample
    lines = [line for line in body.splitlines() if line.strip()]
    sample["dog_index_rows"] = len(lines)
    if lines:
        row = json.loads(lines[0])
        sample["example_mime"] = row.get("mime")
        sample["example_status"] = row.get("status")
        sample["example_length"] = row.get("length")
    return sample


def main() -> None:
    vocabulary = {
        line.strip().casefold()
        for line in (ROOT / "data" / "stack" / "frequency_top5k.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    report = {
        "sample_words": WORDS,
        "enwiki_rights": rights("en.wikipedia.org"),
        "simple_rights": rights("simple.wikipedia.org"),
        "wiktionary_rights": rights("en.wiktionary.org"),
        "enwiki": summarize_wiki(wiki_query("en.wikipedia.org", WORDS), vocabulary),
        "simple": summarize_wiki(wiki_query("simple.wikipedia.org", WORDS), vocabulary),
        "wiktionary": wiktionary_sample(WORDS),
        "common_crawl": common_crawl_note(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
