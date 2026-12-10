"""The registry of reference sources, and the code that downloads and normalises them.

Every source ends up as one JSON-lines file per kind, in one of three shapes:

    dictionary   {"w": word, "defs": [definition, ...]}      one row per word
    thesaurus    {"w": word, "syn": [word, ...]}             one row per word
    examples, idioms, phrasebook   {"p": phrase}             one row per phrase

Adding a source is one registry entry plus, for a new file format, one parser
function below. Nothing else needs to know how many sources there are.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

KINDS = ("dictionary", "thesaurus", "examples", "idioms", "phrasebook")
PHRASE_KINDS = ("examples", "idioms", "phrasebook")
_SENSE = re.compile(r"\s(?=\d+\.\s)")
_WORDISH = re.compile(r"[A-Za-z][A-Za-z' \-]*")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Source:
    name: str
    kinds: tuple[str, ...]
    licence: str
    url: str = ""
    sha256: str = ""
    parser: str = ""
    local: str = ""
    note: str = ""
    extra: dict = field(default_factory=dict, compare=False)

    @property
    def is_local(self) -> bool:
        return bool(self.local)


def load_registry(path: Path | None = None) -> list[Source]:
    path = path or repo_root() / "data" / "refs" / "registry.json"
    sources = []
    seen = set()
    for row in json.loads(path.read_text(encoding="utf-8"))["sources"]:
        kinds = tuple(row["kinds"])
        if row["name"] in seen:
            raise ValueError(f"duplicate source name {row['name']}")
        seen.add(row["name"])
        for kind in kinds:
            if kind not in KINDS:
                raise ValueError(f"{row['name']}: unknown kind {kind}")
        if not row.get("licence"):
            raise ValueError(f"{row['name']}: a licence is required")
        if row.get("local"):
            if len(kinds) != 1:
                raise ValueError(f"{row['name']}: a local source has exactly one kind")
        elif not (row.get("url") and row.get("sha256") and row.get("parser") in PARSERS):
            raise ValueError(f"{row['name']}: a remote source needs url, sha256 and a known parser")
        sources.append(
            Source(
                name=row["name"], kinds=kinds, licence=row["licence"], url=row.get("url", ""),
                sha256=row.get("sha256", ""), parser=row.get("parser", ""), local=row.get("local", ""),
                note=row.get("note", ""),
            )
        )
    return sources


def cache_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "data" / "refs" / "cache"


def normalised_path(source: Source, kind: str, root: Path | None = None) -> Path:
    if source.is_local:
        return (root or repo_root()) / source.local
    return cache_dir(root) / "norm" / f"{source.name}.{kind}.jsonl"


# ---- parsers: raw bytes -> {kind: iterable of rows} ----------------------------------------


def parse_webster_json(raw: bytes) -> dict:
    data = json.loads(raw.decode("utf-8"))
    rows = []
    for word in sorted(data):
        text = " ".join(str(data[word]).split())
        if not text or not _WORDISH.fullmatch(word):
            continue
        senses = [s.strip() for s in _SENSE.split(" " + text) if s.strip()]
        senses = [re.sub(r"^\d+\.\s+", "", s) for s in senses]
        rows.append({"w": word.lower(), "defs": [s for s in senses if s]})
    return {"dictionary": rows}


def parse_wn_lmf_xml_gz(raw: bytes) -> dict:
    root = ET.fromstring(gzip.decompress(raw))
    lexicon = root.find("Lexicon")
    entry_word: dict[str, str] = {}
    word_synsets: dict[str, list[str]] = {}
    for entry in lexicon.iter("LexicalEntry"):
        word = entry.find("Lemma").get("writtenForm").lower()
        entry_word[entry.get("id")] = word
        for sense in entry.iter("Sense"):
            word_synsets.setdefault(word, []).append(sense.get("synset"))
    definition: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    examples: list[str] = []
    for synset in lexicon.iter("Synset"):
        sid = synset.get("id")
        found = synset.find("Definition")
        definition[sid] = " ".join((found.text or "").split()) if found is not None else ""
        members[sid] = [entry_word[m] for m in (synset.get("members") or "").split() if m in entry_word]
        for example in synset.iter("Example"):
            text = " ".join((example.text or "").split())
            if text:
                examples.append(text)
    dictionary, thesaurus = [], []
    for word in sorted(word_synsets):
        if not _WORDISH.fullmatch(word):
            continue
        defs, syn = [], []
        for sid in word_synsets[word]:
            if definition.get(sid) and definition[sid] not in defs:
                defs.append(definition[sid])
            for other in members.get(sid, []):
                if other != word and other not in syn:
                    syn.append(other)
        if defs:
            dictionary.append({"w": word, "defs": defs})
        if syn:
            thesaurus.append({"w": word, "syn": syn})
    return {"dictionary": dictionary, "thesaurus": thesaurus, "examples": [{"p": p} for p in sorted(set(examples))]}


def parse_moby_txt(raw: bytes) -> dict:
    rows = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = [p.strip().lower() for p in line.split(",") if p.strip()]
        if len(parts) >= 2 and _WORDISH.fullmatch(parts[0]):
            syn = []
            for other in parts[1:]:
                if other != parts[0] and other not in syn:
                    syn.append(other)
            rows.append({"w": parts[0], "syn": syn})
    rows.sort(key=lambda row: row["w"])
    return {"thesaurus": rows}


def parse_magpie_idiom_types(raw: bytes) -> dict:
    """Only the ``idiom`` field. The corpus sentences are never read into the output."""
    idioms = set()
    for line in raw.decode("utf-8").splitlines():
        if line.strip():
            idioms.add(" ".join(str(json.loads(line)["idiom"]).lower().split()))
    return {"idioms": [{"p": p} for p in sorted(idioms) if p]}


_SKIP_POS = {"name", "character", "symbol", "punct"}
_SKIP_SENSE = {"form-of", "alt-of", "abbreviation", "initialism", "misspelling", "acronym"}
_IDIOM_POS = {"phrase", "proverb", "prep_phrase"}


def parse_wiktextract_jsonl(path) -> dict:
    """English Wiktionary as extracted by wiktextract (kaikki.org). Reads the file line by line.

    Kept: definitions and parts of speech per word, synonyms, made-up usage examples, and
    multi-word entries marked idiomatic or filed as phrases and proverbs. Dropped: proper
    names, inflected-form and alternative-spelling senses, abbreviations, and quotations
    from published works.
    """
    words: dict[str, dict] = {}
    synonyms: dict[str, list[str]] = {}
    examples: set[str] = set()
    idioms: set[str] = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            pos = entry.get("pos") or ""
            word = " ".join(str(entry.get("word") or "").lower().split())
            if not word or pos in _SKIP_POS or not _WORDISH.fullmatch(word):
                continue
            defs, idiomatic = [], pos in _IDIOM_POS
            related = [item.get("word") for item in entry.get("synonyms", [])]
            for sense in entry.get("senses", []):
                tags = set(sense.get("tags", []))
                if tags & _SKIP_SENSE or not sense.get("glosses"):
                    continue
                gloss = " ".join(str(sense["glosses"][-1]).split())
                if gloss and gloss not in defs:
                    defs.append(gloss)
                idiomatic = idiomatic or "idiomatic" in tags
                related.extend(item.get("word") for item in sense.get("synonyms", []))
                for example in sense.get("examples", []):
                    if example.get("type") == "example" and example.get("text"):
                        examples.add(" ".join(str(example["text"]).split()))
            if not defs:
                continue
            row = words.setdefault(word, {"defs": [], "pos": []})
            row["defs"].extend(d for d in defs if d not in row["defs"])
            if pos and pos not in row["pos"]:
                row["pos"].append(pos)
            if idiomatic and " " in word:
                idioms.add(word)
            bucket = synonyms.setdefault(word, [])
            for other in related:
                other = " ".join(str(other or "").lower().split())
                if other and other != word and other not in bucket and _WORDISH.fullmatch(other):
                    bucket.append(other)
    return {
        "dictionary": [{"w": w, "defs": words[w]["defs"], "pos": words[w]["pos"]} for w in sorted(words)],
        "thesaurus": [{"w": w, "syn": synonyms[w]} for w in sorted(synonyms) if synonyms[w]],
        "examples": [{"p": p} for p in sorted(examples)],
        "idioms": [{"p": p} for p in sorted(idioms)],
    }


# Parsers that take a file path, for sources too large to hold in memory as one string.
STREAM_PARSERS = {"wiktextract_jsonl": parse_wiktextract_jsonl}

PARSERS = {
    "wiktextract_jsonl": parse_wiktextract_jsonl,
    "webster_json": parse_webster_json,
    "wn_lmf_xml_gz": parse_wn_lmf_xml_gz,
    "moby_txt": parse_moby_txt,
    "magpie_idiom_types": parse_magpie_idiom_types,
}


def fetch(source: Source, root: Path | None = None, raw_from: Path | None = None) -> dict:
    """Download (or read ``raw_from``), check sha256, normalise. Returns row counts per kind."""
    if source.is_local:
        raise ValueError(f"{source.name} is local; nothing to fetch")
    if source.parser in STREAM_PARSERS:
        path = Path(raw_from) if raw_from is not None else cache_dir(root) / "raw" / source.name
        if raw_from is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(source.url, timeout=600) as response, path.open("wb") as out:  # noqa: S310
                while chunk := response.read(1 << 20):
                    out.write(chunk)
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                hasher.update(chunk)
        digest = hasher.hexdigest()
        if digest != source.sha256:
            raise ValueError(f"{source.name}: sha256 {digest} does not match the registry ({source.sha256})")
        parsed = STREAM_PARSERS[source.parser](path)
    else:
        if raw_from is not None:
            raw = Path(raw_from).read_bytes()
        else:
            with urllib.request.urlopen(source.url, timeout=600) as response:  # noqa: S310 - pinned by sha256
                raw = response.read()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != source.sha256:
            raise ValueError(f"{source.name}: sha256 {digest} does not match the registry ({source.sha256})")
        parsed = PARSERS[source.parser](raw)
    counts = {}
    for kind in source.kinds:
        path = normalised_path(source, kind, root)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = parsed[kind]
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        counts[kind] = len(rows)
    return counts
