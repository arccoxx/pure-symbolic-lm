#!/usr/bin/env python3
"""Build the pruned knowledge stack measured in SIZE_ESTIMATE.md.

Writes data/stack/ (about 3 MB). Does not commit raw ConceptNet, Wiktextract,
Webster, or Wikipedia dumps. Reuses files in --cache when they are already
present (for example /tmp/pslm-probe from the size measurement).

Sources:
  NRL Elovitz 1976 rules (eng_to_ipa.json)
  Webster 1913 defn-ish glosses for FrequencyWords 2018 top 5k wordforms
  English Wikipedia short descriptions for those wordforms
  ConceptNet 5.7 English edges IsA/PartOf/UsedFor/RelatedTo with both
  endpoints in that top-5k list, interned
  a small exact phrasebook (not the 6.5 MB Wikivoyage dump)
  an explicit morphology root list
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

UA = "PslmStackBuild/0.1 (https://github.com/arccoxx/pure-symbolic-lm; pruned stack)"
HEAD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?\Z")
CORE4 = ("IsA", "PartOf", "UsedFor", "RelatedTo")
NRL_URL = "https://raw.githubusercontent.com/greg-kennedy/p5-NRL-TextToPhoneme/master/rules/eng_to_ipa.json"
FREQ_URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/en/en_full.txt"
CONCEPTNET_URL = "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz"
WEBSTER_URL = "https://www.gutenberg.org/cache/epub/29765/pg29765.txt"

# Exact phrases. This is not Wikivoyage (6.5 MB of prose). It is the phrasebook
# layer of the pruned stack: a few dozen literal keys.
PHRASES = [
    ("good morning", "a greeting used before noon"),
    ("good night", "a farewell used at night"),
    ("thank you", "an expression of gratitude"),
    ("excuse me", "a polite interruption or apology"),
    ("where is the station", "a request for the station location"),
    ("how much does this cost", "a request for a price"),
    ("i need a doctor", "a request for medical help"),
    ("the bill please", "a request for the check"),
    ("what time is it", "a request for the clock time"),
    ("i do not understand", "a statement that the utterance was not understood"),
    ("can you help me", "a request for assistance"),
    ("where is the hotel", "a request for the hotel location"),
    ("a table for two", "a reservation request for two people"),
    ("i am lost", "a statement that the speaker cannot find the way"),
    ("call the police", "a request to contact the police"),
    ("good evening", "a greeting used in the evening"),
]

MORPH_ROOTS = [
    "cat", "dog", "help", "play", "kind", "happy", "clean", "read", "write",
    "friend", "hope", "use", "work", "open", "close", "quick", "dark", "light",
    "new", "old", "big", "warm", "cold", "soft", "hard", "clear", "true",
    "false", "fair", "sad", "glad", "move", "turn", "look", "call", "pack",
    "lock", "fill", "walk", "talk", "wash", "paint", "plant", "trust", "care",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure(cache: Path, name: str, url: str) -> Path:
    dest = cache / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"download {url}", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())
    return dest


def load_top(path: Path, n: int = 5000) -> list[str]:
    words = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 2:
                continue
            word = parts[0].lower()
            if HEAD_RE.fullmatch(word):
                words.append(word)
                if len(words) >= n:
                    break
    return words


def norm_head(value: str):
    text = value.strip().lower().replace("\u2019", "'")
    text = re.sub(r"\s+", " ", text)
    if " " in text or not HEAD_RE.fullmatch(text):
        return None
    return text


def strip_webster(path: Path, vocab: set[str]) -> list[dict]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    end = len(lines)
    for i, line in enumerate(lines):
        if line.startswith("*** END OF THE PROJECT GUTENBERG"):
            end = i
            break
    heads = []
    for i in range(end - 1):
        token = lines[i].strip()
        nxt = lines[i + 1]
        if 1 <= len(token) <= 70 and token.isupper() and any(c.isalpha() for c in token) and '"' in nxt[:80]:
            heads.append(i)
    found = {}
    for n, idx in enumerate(heads):
        nxt = heads[n + 1] if n + 1 < len(heads) else end
        key = norm_head(lines[idx].strip())
        if key is None or key not in vocab or key in found:
            continue
        body = lines[idx + 1 : nxt]
        defn = [
            ln.strip()
            for ln in body
            if ln.strip().startswith("Defn:") or re.match(r"^\d+\.\s", ln.strip())
        ]
        gloss = " ".join(defn).strip()
        if not gloss:
            continue
        found[key] = gloss
    return [{"w": w, "g": found[w]} for w in sorted(found)]


def split_concept(uri: str):
    if not uri.startswith("/c/"):
        return None, None
    parts = uri.split("/")
    if len(parts) < 4 or not parts[3]:
        return None, None
    return parts[2], parts[3].replace("_", " ").lower()


def conceptnet_edges(path: Path, vocab: set[str]) -> list[tuple[str, str, str]]:
    edges = set()
    seen = 0
    with gzip.open(path, "rb") as handle:
        for raw in handle:
            seen += 1
            if seen % 5_000_000 == 0:
                print(f"conceptnet {seen} kept {len(edges)}", file=sys.stderr)
            parts = raw.rstrip(b"\r\n").decode("utf-8", "replace").split("\t")
            if len(parts) < 4:
                continue
            rel = parts[1][3:] if parts[1].startswith("/r/") else parts[1]
            if rel not in CORE4:
                continue
            lang_s, subj = split_concept(parts[2])
            lang_o, obj = split_concept(parts[3])
            if lang_s != "en" or lang_o != "en" or not subj or not obj:
                continue
            if " " in subj or " " in obj:
                continue
            if subj in vocab and obj in vocab:
                edges.add((subj, rel, obj))
    return sorted(edges)


def http_json(params: dict) -> dict:
    data = urllib.parse.urlencode(params).encode()
    last = None
    for attempt in range(6):
        req = urllib.request.Request(
            "https://en.wikipedia.org/w/api.php",
            data=data,
            headers={"User-Agent": UA},
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - retry network failures
            last = exc
            time.sleep(min(30, 2**attempt))
    raise RuntimeError(last)


def fetch_descriptions(words: list[str], dest: Path) -> list[dict]:
    if dest.exists() and dest.stat().st_size > 0:
        rows = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines() if line]
        have = {row["w"] for row in rows}
        if len(have) >= 4000:
            print(f"reuse descriptions {len(rows)}", file=sys.stderr)
            return rows
    rows = []
    have = set()
    for i in range(0, len(words), 20):
        batch = words[i : i + 20]
        if i % 500 == 0:
            print(f"wikipedia {i}/{len(words)}", file=sys.stderr)
        payload = http_json(
            {
                "action": "query",
                "prop": "description|pageprops",
                "ppprop": "wikibase_item",
                "redirects": "1",
                "titles": "|".join(batch),
                "format": "json",
                "formatversion": "2",
                "maxlag": "5",
            }
        )
        pages = {}
        for page in payload.get("query", {}).get("pages", []):
            pages[(page.get("title") or "").lower()] = page
        for redir in payload.get("query", {}).get("redirects", []) or []:
            src = (redir.get("from") or "").lower()
            dst = (redir.get("to") or "").lower()
            if src and dst in pages:
                pages[src] = pages[dst]
        for word in batch:
            page = pages.get(word)
            if not page or page.get("missing"):
                continue
            desc = page.get("description") or ""
            if not desc or word in have:
                continue
            have.add(word)
            rows.append(
                {
                    "w": word,
                    "d": desc,
                    "q": (page.get("pageprops") or {}).get("wikibase_item") or "",
                    "origin": page.get("descriptionsource") or "",
                }
            )
        time.sleep(0.05)
    rows.sort(key=lambda row: row["w"])
    dest.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return rows


def write_intern(edges: list[tuple[str, str, str]], strings_path: Path, edges_path: Path):
    tokens = sorted({tok for edge in edges for tok in edge})
    index = {tok: i for i, tok in enumerate(tokens)}
    strings_path.write_text("".join(tok + "\n" for tok in tokens), encoding="utf-8")
    lines = [f"{index[s]}\t{index[r]}\t{index[o]}\n" for s, r, o in edges]
    edges_path.write_text("".join(lines), encoding="utf-8")
    return len(tokens)


def write_jsonl(path: Path, rows: list[dict]):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="/tmp/pslm-probe")
    parser.add_argument("--out", default="data/stack")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    cache = Path(args.cache)
    out = Path(args.out)
    if not out.is_absolute():
        out = repo / out
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    freq = ensure(cache, "en_full.txt", FREQ_URL)
    nrl = ensure(cache, "eng_to_ipa.json", NRL_URL)
    webster = ensure(cache, "webster1913.txt", WEBSTER_URL)
    concept = ensure(cache, "conceptnet-assertions-5.7.0.csv.gz", CONCEPTNET_URL)
    words = load_top(freq)
    vocab = set(words)
    (out / "frequency_top5k.txt").write_text("".join(w + "\n" for w in words), encoding="utf-8")
    nrl_bytes = nrl.read_bytes()
    (out / "nrl_rules.json").write_bytes(nrl_bytes)

    print("webster", file=sys.stderr)
    glosses = strip_webster(webster, vocab)
    write_jsonl(out / "webster_top5k.jsonl", glosses)

    print("descriptions", file=sys.stderr)
    descriptions = fetch_descriptions(words, out / "descriptions_top5k.jsonl")

    print("conceptnet", file=sys.stderr)
    edges = conceptnet_edges(concept, vocab)
    n_strings = write_intern(edges, out / "ontology_strings.txt", out / "ontology_edges.tsv")

    write_jsonl(out / "phrasebook.jsonl", [{"k": k, "v": v} for k, v in PHRASES])
    (out / "morph_roots.txt").write_text("".join(w + "\n" for w in MORPH_ROOTS), encoding="utf-8")
    (out / "corrections.jsonl").write_text("", encoding="utf-8")

    files = {}
    total = 0
    for path in sorted(out.iterdir()):
        if path.name == "manifest.json" or not path.is_file():
            continue
        size = path.stat().st_size
        total += size
        files[path.name] = {"bytes": size, "sha256": sha256_file(path)}
    manifest = {
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stack_bytes": total,
        "files": files,
        "counts": {
            "frequency_wordforms": len(words),
            "nrl_bytes": len(nrl_bytes),
            "webster_entries": len(glosses),
            "descriptions": len(descriptions),
            "ontology_edges": len(edges),
            "ontology_strings": n_strings,
            "phrases": len(PHRASES),
            "morph_roots": len(MORPH_ROOTS),
        },
        "sources": {
            "frequency": {"url": FREQ_URL, "sha256": sha256_file(freq), "note": "FrequencyWords 2018 en_full.txt, top 5000 wordforms"},
            "nrl": {"url": NRL_URL, "sha256": sha256_file(nrl), "note": "Elovitz 1976 rules via greg-kennedy eng_to_ipa.json"},
            "webster": {"url": WEBSTER_URL, "sha256": sha256_file(webster), "note": "PG 29765, defn-ish lines, top-5k headwords only"},
            "conceptnet": {"url": CONCEPTNET_URL, "note": "ConceptNet 5.7.0 assertions, core four relations, both ends in top 5k, interned"},
            "descriptions": {"url": "https://en.wikipedia.org/w/api.php", "note": "English Wikipedia short descriptions, descriptionsource as returned"},
            "phrasebook": {"note": "Hand-listed exact phrases. Wikivoyage prose was not included; it was 6.5 MB."},
        },
        "licenses": {
            "nrl_rules": "upstream p5-NRL-TextToPhoneme rules file, attributed",
            "webster": "Project Gutenberg public domain",
            "conceptnet": "CC-BY-SA, ConceptNet 5.7",
            "descriptions": "Wikipedia short descriptions, CC BY-SA",
            "phrasebook": "written for this repository",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"stack_bytes": total, "counts": manifest["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
