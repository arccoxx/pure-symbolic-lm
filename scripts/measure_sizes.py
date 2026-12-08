#!/usr/bin/env python3
"""Measure on-disk size of public sources for each symbolic-LM layer.

Downloads land in a cache outside the repo (default ~/.cache/pslm-size-measure).
Nothing in this script commits upstream corpora. Numbers written to the JSONL
log are measured from bytes actually read, except fields explicitly marked
estimated or left null when a compression pass was skipped.

Our projected record format is pslm-jsonl-v0: UTF-8 JSONL, sorted keys,
separators (',', ':'). It is a projection (short keys, dropped metadata), not a
lossless copy of the upstream file. Lossless size is reported separately as
raw payload bytes and the distributor's compressed file size.

Compression levels:
  gzip-6, zstd-3, xz-1 on every payload we compress
  zstd-19 and xz-9 only when the payload is <= 2 MiB
  payloads spilled past the in-memory cap (32 MiB) get gzip-6 and zstd-3 only
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

UA = (
    "PslmSizeMeasure/0.1 "
    "(https://github.com/arccoxx/pure-symbolic-lm; research size estimate)"
)
SPILL_CAP = 32_000_000
HIGH_LEVEL_MAX = 2_000_000

CORE4 = {"IsA", "PartOf", "UsedFor", "RelatedTo"}
EXTENDED = CORE4 | {
    "HasA",
    "CapableOf",
    "AtLocation",
    "Causes",
    "MadeOf",
    "HasProperty",
    "Synonym",
    "Antonym",
    "DefinedAs",
    "DerivedFrom",
    "MannerOf",
    "Desires",
    "CreatedBy",
    "ReceivesAction",
    "HasPrerequisite",
    "HasContext",
}

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
HEAD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?\Z")
DEF_RE = re.compile(r"<def>(.*?)</def>", re.S | re.I)
TAG_RE = re.compile(r"<[^>]+>")
ROGET_ENTRY_RE = re.compile(r"^\s*#(\d+)\.")
ESPEAK_RULE_RE = re.compile(r"\)")

SOURCES = {
    "nrl_eng_to_ipa": {
        "url": "https://raw.githubusercontent.com/greg-kennedy/p5-NRL-TextToPhoneme/master/rules/eng_to_ipa.json",
        "name": "eng_to_ipa.json",
    },
    "nrl_trans_sno": {
        "url": "https://raw.githubusercontent.com/Lord-Nightmare/NRL_TextToPhonemes/master/snobol/TRANS.SNO",
        "name": "TRANS.SNO",
    },
    "nrl_rsynth_c": {
        "url": "https://raw.githubusercontent.com/rhdunn/rsynth/master/english.c",
        "name": "rsynth_english.c",
    },
    "espeak_en_rules": {
        "url": "https://raw.githubusercontent.com/espeak-ng/espeak-ng/1.52.0/dictsource/en_rules",
        "name": "espeak_en_rules.txt",
    },
    "espeak_en_list": {
        "url": "https://raw.githubusercontent.com/espeak-ng/espeak-ng/1.52.0/dictsource/en_list",
        "name": "espeak_en_list.txt",
    },
    "cmudict": {
        "url": "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict",
        "name": "cmudict.dict",
    },
    "freq_en_full": {
        "url": "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/en/en_full.txt",
        "name": "en_full.txt",
    },
    "wordnet": {
        "url": "https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz",
        "name": "wn3.1.dict.tar.gz",
    },
    "gcide": {
        "url": "https://ftp.gnu.org/gnu/gcide/gcide-0.54.tar.xz",
        "name": "gcide-0.54.tar.xz",
    },
    "webster": {
        "url": "https://www.gutenberg.org/cache/epub/29765/pg29765.txt",
        "name": "webster1913.txt",
    },
    "moby": {
        "url": "https://www.gutenberg.org/files/3202/files/mthesaur.txt",
        "name": "mthesaur.txt",
    },
    "roget": {
        "url": "https://www.gutenberg.org/files/3202/files/roget13a.txt",
        "name": "roget13a.txt",
    },
    "tatoeba": {
        "url": "https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2",
        "name": "eng_sentences.tsv.bz2",
    },
    "conceptnet": {
        "url": "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz",
        "name": "conceptnet-assertions-5.7.0.csv.gz",
    },
    "wiktextract": {
        "url": "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz",
        "name": "kaikki-en.jsonl.gz",
    },
    "simplewiki": {
        "url": "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2",
        "name": "simplewiki-pages-articles.xml.bz2",
    },
}

WIKIDATA_BZ2 = "https://dumps.wikimedia.org/wikidatawiki/entities/latest-all.json.bz2"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def human(n):
    if n is None:
        return ""
    n = float(n)
    if abs(n) < 1024:
        return f"{int(n)} B"
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        n /= 1024.0
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
    return f"{n:.2f} PiB"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dumps_line(obj) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        + b"\n"
    )


def read_text(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def norm_head(value: str):
    s = value.strip().lower().replace("_", " ").replace("\u2019", "'")
    s = re.sub(r"\s+", " ", s)
    if " " in s:
        return None
    if HEAD_RE.fullmatch(s):
        return s
    return None


def strip_tags(value: str) -> str:
    text = TAG_RE.sub(" ", value)
    text = (
        text.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&apos;", "'")
    )
    return re.sub(r"\s+", " ", text).strip()


class PipeCounter:
    def __init__(self, cmd):
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.out = 0
        self.err = None
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        try:
            assert self.proc.stdout is not None
            while True:
                chunk = self.proc.stdout.read(1 << 20)
                if not chunk:
                    break
                self.out += len(chunk)
        except Exception as exc:  # pragma: no cover - defensive
            self.err = str(exc)

    def write(self, data: bytes):
        assert self.proc.stdin is not None
        self.proc.stdin.write(data)

    def close(self):
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        self._thread.join()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"{self.proc.args} exited {rc}")
        if self.err:
            raise RuntimeError(self.err)


class ByteCount:
    def __init__(self):
        self.n = 0

    def write(self, data: bytes):
        self.n += len(data)
        return len(data)

    def flush(self):
        return None


def _pipe(cmd, data: bytes) -> int:
    proc = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return len(proc.stdout)


def compress_bytes(data: bytes) -> dict:
    out = {
        "raw_bytes": len(data),
        "gzip6": len(gzip.compress(data, compresslevel=6, mtime=0)),
        "zstd3": _pipe(["zstd", "-q", "-3", "-c"], data),
        "xz1": _pipe(["xz", "-1", "-c"], data),
        "estimated": False,
    }
    if len(data) <= HIGH_LEVEL_MAX:
        out["zstd19"] = _pipe(["zstd", "-q", "-19", "-c"], data)
        out["xz9"] = _pipe(["xz", "-9", "-c"], data)
    else:
        out["zstd19"] = None
        out["xz9"] = None
        out["high_level_note"] = "zstd-19 and xz-9 skipped; payload larger than 2 MiB"
    return out


class Acc:
    """Accumulate JSONL bytes. Spill to streaming gzip-6 and zstd-3 past the cap."""

    def __init__(self, cap: int = SPILL_CAP):
        self.cap = cap
        self.buf = bytearray()
        self.raw = 0
        self.n = 0
        self.spilled = False
        self._gz = None
        self._gz_dest = None
        self._zstd = None

    def add_obj(self, obj):
        self.add_line(dumps_line(obj))

    def add_line(self, line: bytes):
        self.n += 1
        self.raw += len(line)
        if not self.spilled:
            if len(self.buf) + len(line) <= self.cap:
                self.buf += line
                return
            self._spill()
        assert self._gz is not None and self._zstd is not None
        self._gz.write(line)
        self._zstd.write(line)

    def _spill(self):
        self.spilled = True
        self._gz_dest = ByteCount()
        self._gz = gzip.GzipFile(fileobj=self._gz_dest, mode="wb", compresslevel=6, mtime=0)
        self._zstd = PipeCounter(["zstd", "-q", "-3", "-c"])
        if self.buf:
            blob = bytes(self.buf)
            self.buf.clear()
            self._gz.write(blob)
            self._zstd.write(blob)

    def finish(self) -> dict:
        if not self.spilled:
            stats = compress_bytes(bytes(self.buf))
            return {
                "records": self.n,
                "jsonl_bytes": self.raw,
                "gzip6": stats["gzip6"],
                "zstd3": stats["zstd3"],
                "xz1": stats["xz1"],
                "zstd19": stats.get("zstd19"),
                "xz9": stats.get("xz9"),
                "spilled": False,
                "estimated": False,
            }
        assert self._gz is not None and self._zstd is not None and self._gz_dest is not None
        self._gz.close()
        self._zstd.close()
        return {
            "records": self.n,
            "jsonl_bytes": self.raw,
            "gzip6": self._gz_dest.n,
            "zstd3": self._zstd.out,
            "xz1": None,
            "zstd19": None,
            "xz9": None,
            "spilled": True,
            "xz_note": "xz not run; payload exceeded 32 MiB in-memory cap",
            "estimated": False,
        }


class Intern:
    def __init__(self, store_limit: int = 2_000_000):
        self.map = {}
        self.table_bytes = 0
        self.rec_bytes = 0
        self.n = 0
        self.edges = []
        self.store_limit = store_limit
        self.stored = True

    def add(self, subj: str, rel: str, obj: str):
        ids = []
        for tok in (subj, rel, obj):
            i = self.map.get(tok)
            if i is None:
                i = len(self.map)
                self.map[tok] = i
                self.table_bytes += len(tok.encode("utf-8")) + 1
            ids.append(i)
        self.rec_bytes += len(f"{ids[0]}\t{ids[1]}\t{ids[2]}\n".encode("ascii"))
        self.n += 1
        if self.stored:
            if len(self.edges) >= self.store_limit:
                self.stored = False
                self.edges.clear()
            else:
                self.edges.append(tuple(ids))

    def finish(self) -> dict:
        total = self.table_bytes + self.rec_bytes
        out = {
            "records": self.n,
            "strings": len(self.map),
            "string_table_bytes": self.table_bytes,
            "records_bytes": self.rec_bytes,
            "intern_tsv_bytes": total,
            "estimated": False,
        }
        if self.n == 0:
            out.update({"gzip6": 0, "zstd3": 0, "xz1": 0, "zstd19": 0, "xz9": 0})
            return out
        if not self.stored:
            out.update(
                {
                    "gzip6": None,
                    "zstd3": None,
                    "xz1": None,
                    "note": "uncompressed interned size is measured; compressed size not run (edge store cap)",
                }
            )
            return out
        strings = [None] * len(self.map)
        for text, i in self.map.items():
            strings[i] = text
        table = "".join(s + "\n" for s in strings).encode("utf-8")
        rec = "".join(f"{a}\t{b}\t{c}\n" for a, b, c in self.edges).encode("ascii")
        stats = compress_bytes(table + rec)
        out.update(
            {
                "gzip6": stats["gzip6"],
                "zstd3": stats["zstd3"],
                "xz1": stats["xz1"],
                "zstd19": stats.get("zstd19"),
                "xz9": stats.get("xz9"),
            }
        )
        return out


def host_info() -> dict:
    info = {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "processor": platform.processor(),
    }
    try:
        lines = Path("/proc/cpuinfo").read_text(errors="replace").splitlines()
        models = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("model name")]
        info["cpu_model"] = models[0] if models else None
        info["cpu_threads"] = len(models) or None
    except OSError:
        pass
    try:
        mem = {}
        for ln in Path("/proc/meminfo").read_text(errors="replace").splitlines():
            if ln.startswith(("MemTotal", "MemAvailable")):
                key, rest = ln.split(":", 1)
                mem[key] = int(rest.strip().split()[0])
        info["meminfo_kib"] = mem
    except OSError:
        pass
    return info


def git_info(repo: Path) -> dict:
    def run(args):
        return subprocess.check_output(args, cwd=repo, text=True).strip()

    head = run(["git", "rev-parse", "HEAD"])
    dirty = bool(run(["git", "status", "--porcelain"]))
    return {"head": head, "dirty": dirty, "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"])}


def http_bytes(url: str, data: bytes | None = None, timeout: int = 90) -> bytes:
    last = None
    for attempt in range(6):
        req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in (429, 503, 502, 504) or exc.code >= 500:
                time.sleep(min(60, 2**attempt))
                continue
            raise
        except urllib.error.URLError as exc:
            last = exc
            time.sleep(min(60, 2**attempt))
    raise RuntimeError(f"GET failed for {url}: {last}")


def http_json(url: str, params: dict | None = None) -> dict:
    data = None
    target = url
    if params is not None:
        data = urllib.parse.urlencode(params).encode("utf-8")
    body = http_bytes(target, data=data)
    parsed = json.loads(body)
    if isinstance(parsed, dict) and parsed.get("error", {}).get("code") == "maxlag":
        time.sleep(5)
        body = http_bytes(target, data=data)
        parsed = json.loads(body)
    return parsed


def head_info(url: str) -> dict:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        headers = resp.headers
        length = headers.get("Content-Length")
        return {
            "url": resp.geturl(),
            "status": resp.status,
            "content_length": int(length) if length else None,
            "content_type": headers.get("Content-Type"),
            "last_modified": headers.get("Last-Modified"),
            "etag": headers.get("ETag"),
        }


def ensure_download(cache: Path, key: str) -> Path:
    meta = SOURCES[key]
    dest = cache / meta["name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        info = head_info(meta["url"])
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        info = {"error": str(exc), "content_length": None}
        print(f"HEAD failed for {key}: {exc}", file=sys.stderr)
    expected = info.get("content_length")
    if dest.exists() and dest.stat().st_size > 0 and (not expected or dest.stat().st_size == expected):
        return dest
    tmp = dest.with_suffix(dest.suffix + ".partial")
    print(f"downloading {meta['url']}", file=sys.stderr)
    cmd = [
        "curl",
        "-fL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-A",
        UA,
        "-o",
        str(tmp),
        meta["url"],
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dest)
    if expected and dest.stat().st_size != expected:
        raise RuntimeError(f"size mismatch for {dest}: got {dest.stat().st_size} expected {expected}")
    return dest


def file_pin(path: Path) -> dict:
    return {"path_name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def load_freq(path: Path, limit: int = 100_000):
    words = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 2:
                continue
            word = parts[0].lower()
            if HEAD_RE.fullmatch(word):
                try:
                    count = int(parts[1])
                except ValueError:
                    continue
                words.append((word, count))
                if len(words) >= limit:
                    break
    sets = {}
    cutoffs = {}
    for n in (5000, 20000, 100000):
        chunk = words[:n]
        sets[n] = {w for w, _ in chunk}
        if chunk:
            cutoffs[n] = {"word": chunk[-1][0], "count": chunk[-1][1], "kept": len(chunk)}
    return words, sets, cutoffs


def best_xz(stats: dict):
    if not stats:
        return None
    if stats.get("xz9") is not None:
        return stats["xz9"]
    return stats.get("xz1")


def best_zstd(stats: dict):
    if not stats:
        return None
    if stats.get("zstd19") is not None:
        return stats["zstd19"]
    return stats.get("zstd3")


def row_from_payload(layer, source, version, url, entries, unit, payload: bytes, our: dict | None, notes: str, **extra):
    comp = compress_bytes(payload)
    our = our or {}
    return {
        "layer": layer,
        "source": source,
        "version": version,
        "url": url,
        "entries": entries,
        "entry_unit": unit,
        "raw_bytes": len(payload),
        "gzip6": comp["gzip6"],
        "xz_bytes": best_xz(comp),
        "xz_level": "xz-9" if comp.get("xz9") is not None else "xz-1",
        "zstd_bytes": best_zstd(comp),
        "zstd_level": "zstd-19" if comp.get("zstd19") is not None else "zstd-3",
        "gzip6_also": comp["gzip6"],
        "zstd3": comp["zstd3"],
        "xz1": comp["xz1"],
        "our_jsonl_bytes": our.get("jsonl_bytes"),
        "our_jsonl_gzip6": our.get("gzip6"),
        "our_jsonl_zstd3": our.get("zstd3"),
        "our_jsonl_xz1": our.get("xz1"),
        "estimated": False,
        "notes": notes,
        **extra,
    }


def acc_row(layer, source, version, url, acc_stats, unit, notes, raw_bytes=None, distributed_bytes=None, **extra):
    return {
        "layer": layer,
        "source": source,
        "version": version,
        "url": url,
        "entries": acc_stats.get("records"),
        "entry_unit": unit,
        "raw_bytes": raw_bytes if raw_bytes is not None else acc_stats.get("jsonl_bytes"),
        "distributed_bytes": distributed_bytes,
        "gzip6": acc_stats.get("gzip6") if raw_bytes is None else None,
        "xz_bytes": acc_stats.get("xz9") if acc_stats.get("xz9") is not None else acc_stats.get("xz1"),
        "xz_level": "xz-9" if acc_stats.get("xz9") is not None else ("xz-1" if acc_stats.get("xz1") is not None else None),
        "zstd_bytes": acc_stats.get("zstd19") if acc_stats.get("zstd19") is not None else acc_stats.get("zstd3"),
        "zstd_level": "zstd-19" if acc_stats.get("zstd19") is not None else ("zstd-3" if acc_stats.get("zstd3") is not None else None),
        "our_jsonl_bytes": acc_stats.get("jsonl_bytes"),
        "our_jsonl_gzip6": acc_stats.get("gzip6"),
        "our_jsonl_zstd3": acc_stats.get("zstd3"),
        "our_jsonl_xz1": acc_stats.get("xz1"),
        "estimated": False,
        "notes": notes,
        **extra,
    }


def measure_nrl(path: Path, rows: list):
    payload = path.read_bytes()
    data = json.loads(payload)
    rules = []
    for group, items in data.items():
        for rule in items:
            rules.append({"l": "g2p", "src": "nrl-elovitz-1976", "g": group, "rule": rule})
    acc = Acc()
    for rule in rules:
        acc.add_obj(rule)
    stats = acc.finish()
    comp = compress_bytes(payload)
    version = "greg-kennedy/p5-NRL-TextToPhoneme rules/eng_to_ipa.json (master; bytes pinned by sha256)"
    url = SOURCES["nrl_eng_to_ipa"]["url"]
    rows.append(
        row_from_payload(
            "g2p rules",
            "NRL / Elovitz 1976 English-to-IPA rules",
            version,
            url,
            len(rules),
            "rules",
            payload,
            stats,
            "Digitization of the 1976 NRL letter-to-sound tables. Lossless file is already JSON. our-format wraps each rule.",
        )
    )
    return {
        "rules": len(rules),
        "groups": len(data),
        "our": stats,
        "recompress": comp,
        "pin": file_pin(path),
    }


def measure_trans(path: Path, rows: list):
    payload = path.read_bytes()
    text = payload.decode("utf-8", "replace")
    rule_lines = [ln for ln in text.splitlines() if "=/" in ln]
    version = "Lord-Nightmare/NRL_TextToPhonemes snobol/TRANS.SNO (master; sha256-pinned)"
    url = SOURCES["nrl_trans_sno"]["url"]
    rows.append(
        row_from_payload(
            "g2p rules",
            "NRL TRANS.SNO (SNOBOL source of the same 1976 rules)",
            version,
            url,
            len(rule_lines),
            "source lines containing =/",
            payload,
            None,
            "Includes the SNOBOL program, not only the rule tables. Rule count is lines containing '=/' . Not an independent ruleset.",
        )
    )
    return {"ruleish_lines": len(rule_lines), "pin": file_pin(path)}


def measure_rsynth(path: Path, rows: list):
    payload = path.read_bytes()
    text = payload.decode("utf-8", "replace")
    rule_lines = [ln for ln in text.splitlines() if "=/" in ln]
    rows.append(
        row_from_payload(
            "g2p rules",
            "rsynth english.c (NRL-derived C encoding)",
            "rhdunn/rsynth master english.c (sha256-pinned)",
            SOURCES["nrl_rsynth_c"]["url"],
            len(rule_lines),
            "source lines containing =/",
            payload,
            None,
            "This translation unit is the rsynth driver. The 1976 rule strings are not in this file (zero '=/' lines); the digitized rules are eng_to_ipa.json and TRANS.SNO. Size is reported so the C derivative is not mistaken for a missing multi-megabyte table.",
        )
    )
    return {"ruleish_lines": len(rule_lines), "pin": file_pin(path)}


def measure_espeak_rules(path: Path, rows: list):
    payload = path.read_bytes()
    text = payload.decode("utf-8", "replace")
    directives = rules = replace_maps = 0
    in_replace = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if stripped.startswith("."):
            directives += 1
            in_replace = stripped.startswith(".replace")
            continue
        if in_replace:
            replace_maps += 1
        else:
            rules += 1
    acc = Acc()
    # Project each non-comment rule/replace line. Directives stay in the raw file only.
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("."):
            continue
        acc.add_obj({"l": "g2p", "src": "espeak-ng-1.52.0-en_rules", "line": stripped})
    stats = acc.finish()
    rows.append(
        row_from_payload(
            "g2p rules",
            "eSpeak-ng English letter-to-sound rules",
            "espeak-ng tag 1.52.0 dictsource/en_rules",
            SOURCES["espeak_en_rules"]["url"],
            rules,
            "rule lines (excludes comments, directives, .replace maps)",
            payload,
            stats,
            f"Also {replace_maps} .replace character maps and {directives} directives. GPL-3.0 text. This is not the 1976 NRL set.",
            extra_counts={"replace_maps": replace_maps, "directives": directives, "projected_lines": stats["records"]},
        )
    )
    return {"rules": rules, "replace_maps": replace_maps, "directives": directives, "our": stats, "pin": file_pin(path)}


def measure_espeak_list(path: Path, rows: list):
    payload = path.read_bytes()
    text = payload.decode("utf-8", "replace")
    acc = Acc()
    entries = 0
    for line in text.splitlines():
        if "\t" not in line:
            continue
        left, right = line.split("\t", 1)
        word = left.strip()
        if not word or word.startswith("//"):
            continue
        entries += 1
        acc.add_obj({"l": "lex", "src": "espeak-ng-1.52.0-en_list", "w": word, "p": right.strip()})
    stats = acc.finish()
    rows.append(
        row_from_payload(
            "g2p lexicon exceptions",
            "eSpeak-ng English exception list",
            "espeak-ng tag 1.52.0 dictsource/en_list",
            SOURCES["espeak_en_list"]["url"],
            entries,
            "tab-separated exception pronunciations",
            payload,
            stats,
            "Hand exceptions consulted before the en_rules letter-to-sound rules. Not CMUdict.",
        )
    )
    return {"entries": entries, "our": stats, "pin": file_pin(path)}


def measure_cmudict(path: Path, rows: list):
    payload = path.read_bytes()
    acc = Acc()
    entries = comments = 0
    for line in payload.decode("utf-8", "replace").splitlines():
        if not line or line.startswith(";;;"):
            comments += 1
            continue
        word, _, phon = line.partition(" ")
        if not phon:
            continue
        entries += 1
        acc.add_obj({"l": "lex", "src": "cmudict", "w": word, "p": phon.strip()})
    stats = acc.finish()
    rows.append(
        row_from_payload(
            "g2p lexicon (alternative to rules)",
            "CMU Pronouncing Dictionary",
            "cmusphinx/cmudict master cmudict.dict (sha256-pinned; branch not a release tag)",
            SOURCES["cmudict"]["url"],
            entries,
            "pronunciation entries (including alternates such as WORD(2))",
            payload,
            stats,
            "Lexicon alternative, not a rule table. Often cited near 3.5 MB raw. Comments excluded from entry count.",
        )
    )
    return {"entries": entries, "comment_lines": comments, "our": stats, "pin": file_pin(path)}


def parse_wordnet_line(line: str):
    if " | " not in line or line.startswith("  "):
        return None
    left, gloss = line.split(" | ", 1)
    toks = left.split()
    if len(toks) < 4:
        return None
    try:
        w_cnt = int(toks[3], 16)
    except ValueError:
        return None
    i = 4
    lemmas = []
    if len(toks) < 4 + 2 * w_cnt + 1:
        return None
    for _ in range(w_cnt):
        lemmas.append(toks[i])
        i += 2
    try:
        p_cnt = int(toks[i])
    except ValueError:
        return None
    i += 1
    ptrs = []
    for _ in range(p_cnt):
        if i + 3 >= len(toks):
            break
        ptrs.append((toks[i], toks[i + 1], toks[i + 2]))
        i += 4
    return {
        "offset": toks[0],
        "pos": toks[2],
        "lemmas": lemmas,
        "gloss": gloss.strip(),
        "ptrs": ptrs,
    }


def measure_wordnet(path: Path, vocabs, rows: list):
    synsets = []
    raw_members = 0
    data_bytes = 0
    with tarfile.open(path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.isfile():
                raw_members += member.size
            if member.name.startswith("dict/data.") and member.isfile():
                data_bytes += member.size
                handle = tf.extractfile(member)
                if handle is None:
                    continue
                for raw in handle:
                    line = raw.decode("utf-8", "replace")
                    parsed = parse_wordnet_line(line)
                    if parsed:
                        synsets.append(parsed)
    by_id = {}
    for syn in synsets:
        by_id[(syn["offset"], syn["pos"])] = syn
    gloss_acc = Acc()
    grouped = Acc()
    subset_acc = {n: Acc() for n in (5000, 20000, 100000)}
    subset_grouped = {n: Acc() for n in (5000, 20000, 100000)}
    pointer_counts = Counter()
    synonym_pairs = 0
    lemma_count = 0
    for syn in synsets:
        lemmas_norm = []
        for lemma in syn["lemmas"]:
            norm = lemma.lower().replace("_", " ")
            lemmas_norm.append(norm)
            lemma_count += 1
        gloss_acc.add_obj(
            {
                "l": "dict",
                "src": "wordnet-3.1",
                "id": syn["offset"] + syn["pos"],
                "p": syn["pos"],
                "w": lemmas_norm,
                "g": syn["gloss"],
            }
        )
        grouped.add_obj(
            {
                "l": "thes",
                "src": "wordnet-3.1",
                "id": syn["offset"] + syn["pos"],
                "p": syn["pos"],
                "w": lemmas_norm,
                "g": syn["gloss"],
            }
        )
        k = len(lemmas_norm)
        synonym_pairs += k * (k - 1) // 2
        for sym, _off, _pos in syn["ptrs"]:
            pointer_counts[sym] += 1
        for n, vocab in vocabs.items():
            matched = []
            for norm in lemmas_norm:
                if " " in norm:
                    continue
                if norm in vocab:
                    matched.append(norm)
            if not matched:
                continue
            subset_grouped[n].add_obj(
                {
                    "l": "thes",
                    "src": "wordnet-3.1",
                    "id": syn["offset"] + syn["pos"],
                    "p": syn["pos"],
                    "w": lemmas_norm,
                    "g": syn["gloss"],
                }
            )
            for word in matched:
                subset_acc[n].add_obj(
                    {
                        "l": "dict",
                        "src": "wordnet-3.1",
                        "w": word,
                        "p": syn["pos"],
                        "g": syn["gloss"],
                    }
                )
    pointer_edges = Acc()
    for syn in synsets:
        src_lemma = syn["lemmas"][0].lower().replace("_", " ") if syn["lemmas"] else ""
        for sym, off, pos in syn["ptrs"]:
            target = by_id.get((off, pos))
            tgt = target["lemmas"][0].lower().replace("_", " ") if target and target["lemmas"] else ""
            pointer_edges.add_obj(
                {"l": "thes", "src": "wordnet-3.1", "a": src_lemma, "r": sym, "b": tgt}
            )
    gloss_stats = gloss_acc.finish()
    grouped_stats = grouped.finish()
    pointer_stats = pointer_edges.finish()
    subset_stats = {str(n): subset_acc[n].finish() for n in subset_acc}
    subset_grouped_stats = {str(n): subset_grouped[n].finish() for n in subset_grouped}
    version = "Princeton WordNet 3.1 (wn3.1.dict.tar.gz, Last-Modified 2012-02-27 on the publisher host)"
    url = SOURCES["wordnet"]["url"]
    rows.append(
        {
            "layer": "dictionary + thesaurus",
            "source": "WordNet 3.1 glosses and synsets",
            "version": version,
            "url": url,
            "entries": len(synsets),
            "entry_unit": "synsets in data.noun/verb/adj/adv",
            "raw_bytes": raw_members,
            "distributed_bytes": path.stat().st_size,
            "distributed_codec": "gzip tar",
            "gzip6": None,
            "xz_bytes": None,
            "zstd_bytes": None,
            "our_jsonl_bytes": gloss_stats["jsonl_bytes"],
            "our_jsonl_gzip6": gloss_stats["gzip6"],
            "our_jsonl_zstd3": gloss_stats["zstd3"],
            "our_jsonl_xz1": gloss_stats["xz1"],
            "estimated": False,
            "notes": (
                f"raw_bytes is the uncompressed tar member sum. data.* files are {data_bytes} bytes. "
                f"Gloss projection is one JSONL record per synset (lemmas + gloss). "
                f"Pointer edges {pointer_stats['records']}; within-synset unordered synonym pairs {synonym_pairs} (count only). "
                f"Lemma tokens {lemma_count}."
            ),
        }
    )
    for n, stats in subset_stats.items():
        rows.append(
            acc_row(
                "dictionary",
                f"WordNet 3.1 glosses for top-{n} wordforms",
                version,
                url,
                stats,
                "word+sense records (synset repeated once per matching lemma)",
                "Exact match of a single-token lemma to FrequencyWords 2018 top-N. Multiword lemmas do not match. Sister lemmas are not copied into this dictionary projection.",
            )
        )
    rows.append(
        acc_row(
            "thesaurus",
            "WordNet 3.1 synset groups",
            version,
            url,
            grouped_stats,
            "synsets",
            "Same gloss payload as the dictionary row, tagged thesaurus. Use pointer-edge row for cross-refs.",
        )
    )
    rows.append(
        acc_row(
            "thesaurus",
            "WordNet 3.1 pointer edges (resolved to one lemma each side)",
            version,
            url,
            pointer_stats,
            "typed pointer edges",
            "Pointer symbol kept (WordNet @ ~ ! #p and the rest). Target lemma is the first lemma of the pointed synset. Not ConceptNet.",
        )
    )
    return {
        "synsets": len(synsets),
        "uncompressed_tar_bytes": raw_members,
        "data_file_bytes": data_bytes,
        "lemma_tokens": lemma_count,
        "synonym_pairs": synonym_pairs,
        "pointer_counts": dict(pointer_counts),
        "gloss_projection": gloss_stats,
        "grouped": grouped_stats,
        "pointer_edges": pointer_stats,
        "dict_topn": subset_stats,
        "thes_topn": subset_grouped_stats,
        "pin": file_pin(path),
    }


def measure_gcide(path: Path, vocabs, rows: list):
    uncompressed = 0
    cide_bytes = 0
    acc_all = Acc()
    acc_top = {n: Acc() for n in (5000, 20000, 100000)}
    entries = 0
    def_bytes = 0
    with tarfile.open(path, "r:xz") as tf:
        for member in tf.getmembers():
            if member.isfile():
                uncompressed += member.size
            name = Path(member.name).name
            if not (name.startswith("CIDE.") and member.isfile()):
                continue
            cide_bytes += member.size
            handle = tf.extractfile(member)
            if handle is None:
                continue
            raw = handle.read()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
            for part in text.split("<ent>")[1:]:
                ent, sep, rest = part.partition("</ent>")
                if not sep:
                    continue
                head = strip_tags(ent)
                defs = [strip_tags(chunk) for chunk in DEF_RE.findall(rest)]
                defs = [d for d in defs if d]
                gloss = " ".join(defs)
                entries += 1
                def_bytes += len(gloss.encode("utf-8"))
                acc_all.add_obj({"l": "dict", "src": "gcide-0.54", "w": head, "g": gloss})
                key = norm_head(head)
                if key is None:
                    continue
                for n, vocab in vocabs.items():
                    if key in vocab:
                        acc_top[n].add_obj({"l": "dict", "src": "gcide-0.54", "w": key, "g": gloss})
    all_stats = acc_all.finish()
    top_stats = {str(n): acc_top[n].finish() for n in acc_top}
    version = "GNU GCIDE 0.54 (gcide-0.54.tar.xz)"
    url = SOURCES["gcide"]["url"]
    rows.append(
        {
            "layer": "dictionary",
            "source": "GCIDE 0.54 definitions",
            "version": version,
            "url": url,
            "entries": entries,
            "entry_unit": "<ent> entries; gloss is concatenated <def> text",
            "raw_bytes": cide_bytes,
            "distributed_bytes": path.stat().st_size,
            "distributed_codec": "xz tar",
            "uncompressed_archive_bytes": uncompressed,
            "def_text_bytes": def_bytes,
            "our_jsonl_bytes": all_stats["jsonl_bytes"],
            "our_jsonl_gzip6": all_stats["gzip6"],
            "our_jsonl_zstd3": all_stats["zstd3"],
            "our_jsonl_xz1": all_stats["xz1"],
            "estimated": False,
            "notes": "raw_bytes is the sum of CIDE.* member sizes (the dictionary text). uncompressed_archive_bytes includes license, fonts, and front matter. Glosses drop etymology and quotations outside <def>.",
        }
    )
    for n, stats in top_stats.items():
        rows.append(
            acc_row(
                "dictionary",
                f"GCIDE 0.54 headwords in top-{n} wordforms",
                version,
                url,
                stats,
                "entries whose normalized headword is in the top-N list",
                "Single-token headwords only. Hyphenated and multiword headwords are excluded from the cut.",
            )
        )
    return {
        "entries": entries,
        "cide_bytes": cide_bytes,
        "uncompressed_archive_bytes": uncompressed,
        "def_text_bytes": def_bytes,
        "our": all_stats,
        "topn": top_stats,
        "pin": file_pin(path),
    }


def measure_webster(path: Path, vocabs, rows: list):
    text = read_text(path)
    lines = text.splitlines()
    end = len(lines)
    for i, line in enumerate(lines):
        if line.startswith("*** END OF THE PROJECT GUTENBERG"):
            end = i
            break
    head_idx = []
    for i in range(end - 1):
        s = lines[i].strip()
        nxt = lines[i + 1]
        if 1 <= len(s) <= 70 and s.isupper() and any(c.isalpha() for c in s) and '"' in nxt[:80]:
            head_idx.append(i)
    acc_all = Acc()
    acc_gloss = Acc()
    acc_top = {n: Acc() for n in (5000, 20000, 100000)}
    body_bytes = 0
    defn_bytes = 0
    for n, idx in enumerate(head_idx):
        nxt = head_idx[n + 1] if n + 1 < len(head_idx) else end
        head = lines[idx].strip()
        body_lines = lines[idx + 1 : nxt]
        body = "\n".join(body_lines).strip()
        body_bytes += len(body.encode("utf-8"))
        defn_lines = [
            ln.strip()
            for ln in body_lines
            if ln.strip().startswith("Defn:") or re.match(r"^\d+\.\s", ln.strip())
        ]
        defn = " ".join(defn_lines)
        defn_bytes += len(defn.encode("utf-8"))
        acc_all.add_obj({"l": "dict", "src": "webster-1913-pg29765", "w": head, "g": body})
        acc_gloss.add_obj({"l": "dict", "src": "webster-1913-pg29765", "w": head, "g": defn})
        key = norm_head(head)
        if key is None:
            continue
        for cutoff, vocab in vocabs.items():
            if key in vocab:
                acc_top[cutoff].add_obj(
                    {"l": "dict", "src": "webster-1913-pg29765", "w": key, "g": defn or body}
                )
    all_stats = acc_all.finish()
    gloss_stats = acc_gloss.finish()
    top_stats = {str(n): acc_top[n].finish() for n in acc_top}
    payload = path.read_bytes()
    comp = compress_bytes(payload) if len(payload) <= 40_000_000 else None
    version = "Project Gutenberg #29765 Webster's Unabridged Dictionary (Webster 1913), file updated 2026-11-12"
    url = SOURCES["webster"]["url"]
    rows.append(
        {
            "layer": "dictionary",
            "source": "Webster 1913 (PG 29765) full entries",
            "version": version,
            "url": url,
            "entries": len(head_idx),
            "entry_unit": "headwords (uppercase line whose next line contains a pronunciation quote)",
            "raw_bytes": len(payload),
            "gzip6": None if comp is None else comp["gzip6"],
            "xz_bytes": None if comp is None else comp["xz1"],
            "xz_level": None if comp is None else "xz-1",
            "zstd_bytes": None if comp is None else comp["zstd3"],
            "zstd_level": None if comp is None else "zstd-3",
            "our_jsonl_bytes": all_stats["jsonl_bytes"],
            "our_jsonl_gzip6": all_stats["gzip6"],
            "our_jsonl_zstd3": all_stats["zstd3"],
            "our_jsonl_xz1": all_stats["xz1"],
            "entry_body_bytes": body_bytes,
            "defn_ish_bytes": defn_bytes,
            "estimated": False,
            "notes": (
                "Headword detector is mechanical and can merge or drop odd entries. "
                "Full-entry JSONL stores the body (pronunciation, etymology, definitions). "
                f"defn-ish text (lines starting with 'Defn:' or 'N. ') is {defn_bytes} bytes before JSON wrapping."
            ),
        }
    )
    rows.append(
        acc_row(
            "dictionary",
            "Webster 1913 defn-ish lines only",
            version,
            url,
            gloss_stats,
            "entries (definition-ish text, may be empty)",
            "Smaller than the full entry because etymology and pronunciation lines are dropped. Parser misses definitions that are not numbered and do not use 'Defn:'.",
        )
    )
    for n, stats in top_stats.items():
        rows.append(
            acc_row(
                "dictionary",
                f"Webster 1913 top-{n} headwords, defn-ish text",
                version,
                url,
                stats,
                "matching single-token headwords",
                "Uses defn-ish text when present, otherwise the full entry body.",
            )
        )
    return {
        "entries": len(head_idx),
        "body_bytes": body_bytes,
        "defn_bytes": defn_bytes,
        "full_entry_jsonl": all_stats,
        "defn_jsonl": gloss_stats,
        "topn": top_stats,
        "recompress": comp,
        "pin": file_pin(path),
    }


def measure_moby(path: Path, vocabs, rows: list):
    text = read_text(path)
    acc = Acc()
    acc_top = {n: Acc() for n in (5000, 20000, 100000)}
    roots = 0
    terms = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if not parts:
            continue
        roots += 1
        terms += len(parts)
        root = parts[0]
        syns = parts[1:]
        acc.add_obj({"l": "thes", "src": "moby-thesaurus-ii", "w": root, "s": syns})
        key = norm_head(root)
        if key is None:
            continue
        for n, vocab in vocabs.items():
            if key in vocab:
                acc_top[n].add_obj({"l": "thes", "src": "moby-thesaurus-ii", "w": key, "s": syns})
    payload = path.read_bytes()
    comp = compress_bytes(payload)
    all_stats = acc.finish()
    top_stats = {str(n): acc_top[n].finish() for n in acc_top}
    version = "Project Gutenberg #3202 files/mthesaur.txt (Moby Thesaurus II), 2025-08-23"
    url = SOURCES["moby"]["url"]
    rows.append(
        {
            "layer": "thesaurus",
            "source": "Moby Thesaurus II",
            "version": version,
            "url": url,
            "entries": roots,
            "entry_unit": "root lines",
            "raw_bytes": len(payload),
            "gzip6": comp["gzip6"],
            "xz_bytes": comp["xz1"],
            "xz_level": "xz-1",
            "zstd_bytes": comp["zstd3"],
            "zstd_level": "zstd-3",
            "our_jsonl_bytes": all_stats["jsonl_bytes"],
            "our_jsonl_gzip6": all_stats["gzip6"],
            "our_jsonl_zstd3": all_stats["zstd3"],
            "our_jsonl_xz1": all_stats["xz1"],
            "listed_terms": terms,
            "estimated": False,
            "notes": "Each line is a comma-separated synonym group; the first field is the root. The raw file is already denser than JSONL. listed_terms counts every comma field.",
        }
    )
    for n, stats in top_stats.items():
        rows.append(
            acc_row(
                "thesaurus",
                f"Moby Thesaurus roots in top-{n} wordforms",
                version,
                url,
                stats,
                "roots",
                "Root must be a single-token match. Synonym lists are kept whole, so rare synonyms ride along.",
            )
        )
    return {
        "roots": roots,
        "listed_terms": terms,
        "our": all_stats,
        "topn": top_stats,
        "recompress": comp,
        "pin": file_pin(path),
    }


def measure_roget(path: Path, rows: list):
    payload = path.read_bytes()
    text = payload.decode("utf-8", "replace")
    entries = sum(1 for ln in text.splitlines() if ROGET_ENTRY_RE.match(ln))
    comp = compress_bytes(payload)
    rows.append(
        {
            "layer": "thesaurus",
            "source": "Roget 1911 (Moby roget13a.txt supplement)",
            "version": "PG #3202 files/roget13a.txt, header says Thesaurus-1911 version 1.02 supplemented 1991-07-18",
            "url": SOURCES["roget"]["url"],
            "entries": entries,
            "entry_unit": "numbered Roget heads matching '^#<digits>.'",
            "raw_bytes": len(payload),
            "gzip6": comp["gzip6"],
            "xz_bytes": comp["xz9"] if comp.get("xz9") is not None else comp["xz1"],
            "xz_level": "xz-9" if comp.get("xz9") is not None else "xz-1",
            "zstd_bytes": comp["zstd19"] if comp.get("zstd19") is not None else comp["zstd3"],
            "zstd_level": "zstd-19" if comp.get("zstd19") is not None else "zstd-3",
            "our_jsonl_bytes": None,
            "our_jsonl_gzip6": None,
            "estimated": False,
            "notes": "Prose category thesaurus shipped beside Moby. No synonym-pair conversion was attempted; that count would be a parser invention. Raw file size is the measurement.",
        }
    )
    return {"entries": entries, "recompress": comp, "pin": file_pin(path)}


def measure_tatoeba(path: Path, vocabs, rows: list):
    raw_bytes = 0
    sentences = 0
    short = Acc()
    constrained = {n: Acc() for n in (5000, 20000)}
    all_acc = Acc()
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            raw = line.encode("utf-8")
            raw_bytes += len(raw)
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            text = parts[2]
            sentences += 1
            all_acc.add_obj({"l": "phr", "src": "tatoeba-eng", "id": parts[0], "t": text})
            tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())
            if 1 <= len(tokens) <= 8:
                short.add_obj({"l": "phr", "src": "tatoeba-eng-len<=8", "id": parts[0], "t": text})
            if tokens:
                for n, vocab in constrained.items():
                    if all(tok in vocabs[n] for tok in tokens):
                        constrained[n].add_obj(
                            {"l": "phr", "src": f"tatoeba-eng-in-top{n}", "id": parts[0], "t": text}
                        )
    all_stats = all_acc.finish()
    short_stats = short.finish()
    cons_stats = {str(n): constrained[n].finish() for n in constrained}
    version = "Tatoeba per-language eng_sentences.tsv.bz2 (Last-Modified 2026-12-05 on downloads.tatoeba.org)"
    url = SOURCES["tatoeba"]["url"]
    rows.append(
        {
            "layer": "phrasebook / sentences",
            "source": "Tatoeba English sentences",
            "version": version,
            "url": url,
            "entries": sentences,
            "entry_unit": "English sentences",
            "raw_bytes": raw_bytes,
            "distributed_bytes": path.stat().st_size,
            "distributed_codec": "bz2",
            "our_jsonl_bytes": all_stats["jsonl_bytes"],
            "our_jsonl_gzip6": all_stats["gzip6"],
            "our_jsonl_zstd3": all_stats["zstd3"],
            "our_jsonl_xz1": all_stats["xz1"],
            "estimated": False,
            "notes": "Sentence collection, not a travel phrasebook. Included because the brief named Tatoeba. Distributed bz2 size is the lossless compressed size.",
        }
    )
    rows.append(
        acc_row(
            "phrasebook / sentences",
            "Tatoeba English sentences of 1 to 8 word tokens",
            version,
            url,
            short_stats,
            "short sentences",
            "Length filter, not a frequency ranking. Tokens are ASCII-letter words.",
        )
    )
    for n, stats in cons_stats.items():
        rows.append(
            acc_row(
                "phrasebook / sentences",
                f"Tatoeba sentences whose tokens all sit in the top-{n} wordforms",
                version,
                url,
                stats,
                "sentences",
                "Closed-vocabulary filter. This is not 'most common phrases'; Tatoeba has no frequency column in this file.",
            )
        )
    return {
        "sentences": sentences,
        "raw_bytes": raw_bytes,
        "our": all_stats,
        "short": short_stats,
        "constrained": cons_stats,
        "pin": file_pin(path),
    }


def split_concept(uri: str):
    if not uri.startswith("/c/"):
        return None, None
    parts = uri.split("/")
    if len(parts) < 4:
        return None, None
    surface = parts[3].replace("_", " ").lower()
    if not surface:
        return parts[2], None
    return parts[2], surface


def measure_conceptnet(path: Path, vocabs, rows: list):
    raw_bytes = 0
    assertions = 0
    rel_counts = Counter()
    en_en = 0
    concepts = set()
    names = [
        "en_en_all",
        "en_en_core4",
        "en_en_extended",
        "en_en_top5k",
        "en_en_top20k",
        "en_en_top100k",
        "en_en_core4_top5k",
        "en_en_core4_top20k",
        "en_en_core4_top100k",
        "en_en_ext_top5k",
        "en_en_ext_top20k",
    ]
    accs = {name: Acc() for name in names}
    interns = {
        "core4_top5k": Intern(),
        "core4_top20k": Intern(),
        "core4_top100k": Intern(),
        "allrel_top5k": Intern(),
        "allrel_top20k": Intern(),
    }
    with gzip.open(path, "rb") as handle:
        for bline in handle:
            raw_bytes += len(bline)
            assertions += 1
            if assertions % 2_000_000 == 0:
                print(f"conceptnet lines {assertions}", file=sys.stderr)
            line = bline.rstrip(b"\r\n").decode("utf-8", "replace")
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            rel_uri, start, end = parts[1], parts[2], parts[3]
            rel = rel_uri[3:] if rel_uri.startswith("/r/") else rel_uri
            rel_counts[rel] += 1
            lang_s, subj = split_concept(start)
            lang_o, obj = split_concept(end)
            if lang_s != "en" or lang_o != "en" or not subj or not obj:
                continue
            en_en += 1
            concepts.add(subj)
            concepts.add(obj)
            record = dumps_line({"l": "onto", "s": subj, "r": rel, "o": obj})
            accs["en_en_all"].add_line(record)
            in_core = rel in CORE4
            in_ext = rel in EXTENDED
            if in_core:
                accs["en_en_core4"].add_line(record)
            if in_ext:
                accs["en_en_extended"].add_line(record)
            membership = {}
            for n, vocab in vocabs.items():
                membership[n] = (" " not in subj and subj in vocab) and (" " not in obj and obj in vocab)
            if membership[5000]:
                accs["en_en_top5k"].add_line(record)
                interns["allrel_top5k"].add(subj, rel, obj)
            if membership[20000]:
                accs["en_en_top20k"].add_line(record)
                interns["allrel_top20k"].add(subj, rel, obj)
            if membership[100000]:
                accs["en_en_top100k"].add_line(record)
            if in_core and membership[5000]:
                accs["en_en_core4_top5k"].add_line(record)
                interns["core4_top5k"].add(subj, rel, obj)
            if in_core and membership[20000]:
                accs["en_en_core4_top20k"].add_line(record)
                interns["core4_top20k"].add(subj, rel, obj)
            if in_core and membership[100000]:
                accs["en_en_core4_top100k"].add_line(record)
                interns["core4_top100k"].add(subj, rel, obj)
            if in_ext and membership[5000]:
                accs["en_en_ext_top5k"].add_line(record)
            if in_ext and membership[20000]:
                accs["en_en_ext_top20k"].add_line(record)
    stats = {name: acc.finish() for name, acc in accs.items()}
    intern_stats = {name: intern.finish() for name, intern in interns.items()}
    version = "ConceptNet 5.7.0 assertions CSV (conceptnet-assertions-5.7.0.csv.gz, Last-Modified 2019-07-03)"
    url = SOURCES["conceptnet"]["url"]
    top_rels = rel_counts.most_common(15)
    rows.append(
        {
            "layer": "ontology",
            "source": "ConceptNet 5.7 assertions, all languages",
            "version": version,
            "url": url,
            "entries": assertions,
            "entry_unit": "assertion rows",
            "raw_bytes": raw_bytes,
            "distributed_bytes": path.stat().st_size,
            "distributed_codec": "gzip",
            "our_jsonl_bytes": None,
            "estimated": False,
            "notes": (
                "Lossless size is the CSV. our-format is not built for the multilingual file. "
                f"Top relations by raw row count: {top_rels}."
            ),
        }
    )
    labels = [
        ("en_en_all", "ConceptNet 5.7 English–English, all relations", "both endpoints /c/en/; surface underscores become spaces; POS suffix dropped"),
        ("en_en_core4", "ConceptNet 5.7 English–English, core relations IsA/PartOf/UsedFor/RelatedTo", "relation whitelist from the brief"),
        ("en_en_extended", "ConceptNet 5.7 English–English, extended relation whitelist", "core four plus HasA, CapableOf, AtLocation, Causes, MadeOf, HasProperty, Synonym, Antonym, DefinedAs, DerivedFrom, MannerOf, Desires, CreatedBy, ReceivesAction, HasPrerequisite, HasContext"),
        ("en_en_top5k", "ConceptNet 5.7 English–English, both ends in top 5k wordforms", "single-token surfaces only"),
        ("en_en_top20k", "ConceptNet 5.7 English–English, both ends in top 20k wordforms", "single-token surfaces only"),
        ("en_en_top100k", "ConceptNet 5.7 English–English, both ends in top 100k wordforms", "single-token surfaces only"),
        ("en_en_core4_top5k", "ConceptNet 5.7 core four relations, both ends in top 5k", "pruning candidate"),
        ("en_en_core4_top20k", "ConceptNet 5.7 core four relations, both ends in top 20k", "pruning candidate"),
        ("en_en_core4_top100k", "ConceptNet 5.7 core four relations, both ends in top 100k", "pruning candidate"),
        ("en_en_ext_top5k", "ConceptNet 5.7 extended relations, both ends in top 5k", "pruning candidate"),
        ("en_en_ext_top20k", "ConceptNet 5.7 extended relations, both ends in top 20k", "pruning candidate"),
    ]
    for key, source, notes in labels:
        rows.append(
            acc_row(
                "ontology",
                source,
                version,
                url,
                stats[key],
                "edges",
                notes + " JSONL drops weight, dataset, and license. Distinct English surfaces are counted once in the layer summary.",
            )
        )
    for key, source in (
        ("core4_top5k", "ConceptNet core4 ∩ top 5k, interned TSV"),
        ("core4_top20k", "ConceptNet core4 ∩ top 20k, interned TSV"),
        ("core4_top100k", "ConceptNet core4 ∩ top 100k, interned TSV"),
        ("allrel_top5k", "ConceptNet all relations ∩ top 5k, interned TSV"),
        ("allrel_top20k", "ConceptNet all relations ∩ top 20k, interned TSV"),
    ):
        st = intern_stats[key]
        rows.append(
            {
                "layer": "ontology",
                "source": source,
                "version": version,
                "url": url,
                "entries": st["records"],
                "entry_unit": "edges",
                "raw_bytes": st["intern_tsv_bytes"],
                "gzip6": st.get("gzip6"),
                "xz_bytes": st.get("xz9") if st.get("xz9") is not None else st.get("xz1"),
                "xz_level": "xz-9" if st.get("xz9") is not None else ("xz-1" if st.get("xz1") is not None else None),
                "zstd_bytes": st.get("zstd19") if st.get("zstd19") is not None else st.get("zstd3"),
                "zstd_level": "zstd-19" if st.get("zstd19") is not None else ("zstd-3" if st.get("zstd3") is not None else None),
                "our_jsonl_bytes": st["intern_tsv_bytes"],
                "our_jsonl_gzip6": st.get("gzip6"),
                "our_jsonl_zstd3": st.get("zstd3"),
                "our_jsonl_xz1": st.get("xz1"),
                "estimated": False,
                "notes": (
                    f"String table {st['string_table_bytes']} bytes ({st['strings']} strings) + records {st['records_bytes']} bytes. "
                    + (st.get("note") or "Compressed figures are of table+records concatenated.")
                ),
            }
        )
    return {
        "assertions": assertions,
        "raw_bytes": raw_bytes,
        "distributed_bytes": path.stat().st_size,
        "en_en": en_en,
        "distinct_en_surfaces": len(concepts),
        "top_relations": top_rels,
        "subsets": stats,
        "intern": intern_stats,
        "pin": file_pin(path),
    }


def measure_wiktextract(path: Path, vocabs, rows: list):
    raw_bytes = 0
    lines = 0
    lang_counts = Counter()
    senses = 0
    all_gloss = Acc()
    first_only = Acc()
    top_all = {n: Acc() for n in (5000, 20000, 100000)}
    top_first = {n: Acc() for n in (5000, 20000, 100000)}
    matched_heads = {n: 0 for n in vocabs}
    with gzip.open(path, "rb") as handle:
        for bline in handle:
            raw_bytes += len(bline)
            lines += 1
            if lines % 200_000 == 0:
                print(f"wiktextract lines {lines}", file=sys.stderr)
            try:
                obj = json.loads(bline)
            except json.JSONDecodeError:
                continue
            word = obj.get("word") or ""
            pos = obj.get("pos") or ""
            lang = obj.get("lang_code") or ""
            lang_counts[lang] += 1
            glosses = []
            for sense in obj.get("senses") or []:
                for gloss in sense.get("glosses") or []:
                    if gloss:
                        glosses.append(gloss)
            if not glosses:
                continue
            senses += len(glosses)
            for gloss in glosses:
                all_gloss.add_obj({"l": "dict", "src": "wiktextract-en", "w": word, "p": pos, "g": gloss})
            first_only.add_obj({"l": "dict", "src": "wiktextract-en", "w": word, "p": pos, "g": glosses[0]})
            key = norm_head(word)
            if key is None:
                continue
            for n, vocab in vocabs.items():
                if key not in vocab:
                    continue
                matched_heads[n] += 1
                top_first[n].add_obj({"l": "dict", "src": "wiktextract-en", "w": key, "p": pos, "g": glosses[0]})
                for gloss in glosses:
                    top_all[n].add_obj({"l": "dict", "src": "wiktextract-en", "w": key, "p": pos, "g": gloss})
    all_stats = all_gloss.finish()
    first_stats = first_only.finish()
    top_all_stats = {str(n): top_all[n].finish() for n in top_all}
    top_first_stats = {str(n): top_first[n].finish() for n in top_first}
    version = "kaikki.org Wiktextract English edition JSONL (Last-Modified 2026-10-30)"
    url = SOURCES["wiktextract"]["url"]
    rows.append(
        {
            "layer": "dictionary",
            "source": "Wiktextract English edition, lossless JSONL",
            "version": version,
            "url": url,
            "entries": lines,
            "entry_unit": "JSONL lines (full Wiktionary entries, not senses)",
            "raw_bytes": raw_bytes,
            "distributed_bytes": path.stat().st_size,
            "distributed_codec": "gzip",
            "our_jsonl_bytes": None,
            "estimated": False,
            "notes": (
                "Lossless size. The gzip file is already the compressed lossless artifact; "
                "it was not recompressed with xz. "
                f"lang_code counts: {lang_counts.most_common(8)}."
            ),
        }
    )
    rows.append(
        acc_row(
            "dictionary",
            "Wiktextract English gloss projection, all senses",
            version,
            url,
            all_stats,
            "glosses",
            "Drops etymology, translations, sounds, and the rest of the Wiktextract object. This is the dictionary text we would store, not the lossless dump.",
            raw_bytes=all_stats["jsonl_bytes"],
        )
    )
    rows.append(
        acc_row(
            "dictionary",
            "Wiktextract English first gloss only",
            version,
            url,
            first_stats,
            "entries with at least one gloss",
            "One gloss per word+pos entry.",
        )
    )
    for n in ("5000", "20000", "100000"):
        rows.append(
            acc_row(
                "dictionary",
                f"Wiktextract top-{n} headwords, all glosses",
                version,
                url,
                top_all_stats[n],
                "glosses",
                f"Matching headwords (not glosses): {matched_heads[int(n)]}. Single-token exact match.",
            )
        )
        rows.append(
            acc_row(
                "dictionary",
                f"Wiktextract top-{n} headwords, first gloss only",
                version,
                url,
                top_first_stats[n],
                "headword entries",
                "Smallest honest Wiktextract dictionary cut at this frequency rank.",
            )
        )
    return {
        "lines": lines,
        "raw_bytes": raw_bytes,
        "distributed_bytes": path.stat().st_size,
        "senses_with_gloss": senses,
        "lang_counts": dict(lang_counts),
        "matched_heads": matched_heads,
        "all_gloss": all_stats,
        "first_gloss": first_stats,
        "top_all": top_all_stats,
        "top_first": top_first_stats,
        "pin": file_pin(path),
    }


def clean_lead(text: str) -> str:
    lead = text.split("\n==", 1)[0]
    lead = re.sub(r"<!--.*?-->", " ", lead, flags=re.S)
    lead = re.sub(r"<ref[^>]*>.*?</ref>", " ", lead, flags=re.S | re.I)
    lead = re.sub(r"<ref[^>]*/>", " ", lead, flags=re.I)
    for _ in range(4):
        updated = re.sub(r"\{\{[^{}]*\}\}", " ", lead)
        if updated == lead:
            break
        lead = updated
    lead = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", lead)
    lead = re.sub(r"'{2,}", "", lead)
    lead = re.sub(r"<[^>]+>", " ", lead)
    lead = re.sub(r"\s+", " ", lead).strip()
    return lead


def measure_simplewiki(path: Path, vocabs, rows: list):
    articles = 0
    redirects = 0
    raw_xml_bytes = 0
    wikitext_bytes = 0
    lead_raw_bytes = 0
    lead_clean_bytes = 0
    all_clean = Acc()
    top_clean = {n: Acc() for n in (5000, 20000, 100000)}
    top_trunc = {n: Acc() for n in (5000, 20000, 100000)}
    title_bytes = 0
    with bz2.open(path, "rb") as handle:
        context = ET.iterparse(handle, events=("start", "end"))
        _, root = next(context)
        for event, elem in context:
            if event != "end" or not elem.tag.endswith("page"):
                continue
            title = ns = body = ""
            redirect = False
            for child in elem:
                tag = child.tag
                if tag.endswith("title"):
                    title = child.text or ""
                elif tag.endswith("ns"):
                    ns = child.text or ""
                elif tag.endswith("redirect"):
                    redirect = True
                elif tag.endswith("revision"):
                    for grand in child:
                        if grand.tag.endswith("text"):
                            body = grand.text or ""
            root.clear()
            if ns != "0":
                continue
            if redirect or body.lstrip().lower().startswith("#redirect"):
                redirects += 1
                continue
            articles += 1
            if articles % 20000 == 0:
                print(f"simplewiki articles {articles}", file=sys.stderr)
            encoded = body.encode("utf-8")
            wikitext_bytes += len(encoded)
            title_bytes += len((title + "\n").encode("utf-8"))
            raw_lead = body.split("\n==", 1)[0]
            lead_raw_bytes += len(raw_lead.encode("utf-8"))
            cleaned = clean_lead(body)
            cleaned_b = cleaned.encode("utf-8")
            lead_clean_bytes += len(cleaned_b)
            all_clean.add_obj({"l": "enc", "src": "simplewiki", "t": title, "x": cleaned})
            key = norm_head(title)
            if key is None:
                continue
            for n, vocab in vocabs.items():
                if key in vocab:
                    top_clean[n].add_obj({"l": "enc", "src": "simplewiki", "t": title, "x": cleaned})
                    top_trunc[n].add_obj(
                        {"l": "enc", "src": "simplewiki", "t": title, "x": cleaned[:400]}
                    )
    all_stats = all_clean.finish()
    top_stats = {str(n): top_clean[n].finish() for n in top_clean}
    trunc_stats = {str(n): top_trunc[n].finish() for n in top_trunc}
    version = (
        "simplewiki-latest-pages-articles.xml.bz2 as served 2026-12-08 "
        "(Last-Modified 2026-12-02). Abstract dumps 404; leads were cut from article wikitext."
    )
    url = SOURCES["simplewiki"]["url"]
    rows.append(
        {
            "layer": "encyclopedia",
            "source": "Simple English Wikipedia article wikitext",
            "version": version,
            "url": url,
            "entries": articles,
            "entry_unit": "ns0 non-redirect articles",
            "raw_bytes": wikitext_bytes,
            "distributed_bytes": path.stat().st_size,
            "distributed_codec": "bz2",
            "redirects_skipped": redirects,
            "our_jsonl_bytes": None,
            "estimated": False,
            "notes": "raw_bytes is article wikitext only, not the XML wrapper. XML stream length is not separately retained. Markup included.",
        }
    )
    rows.append(
        {
            "layer": "encyclopedia",
            "source": "Simple English Wikipedia raw leads (wikitext before the first == heading)",
            "version": version,
            "url": url,
            "entries": articles,
            "entry_unit": "leads",
            "raw_bytes": lead_raw_bytes,
            "our_jsonl_bytes": None,
            "estimated": False,
            "notes": "Still wikitext. No JSON wrapping.",
        }
    )
    rows.append(
        acc_row(
            "encyclopedia",
            "Simple English Wikipedia cleaned leads",
            version,
            url,
            all_stats,
            "articles",
            "Cleaner strips a few template/link/ref patterns and is lossy on nested templates. raw lead text bytes before JSON: "
            + str(lead_clean_bytes)
            + f". Title list bytes {title_bytes}.",
            raw_bytes=lead_clean_bytes,
        )
    )
    for n in ("5000", "20000", "100000"):
        rows.append(
            acc_row(
                "encyclopedia",
                f"Simple English Wikipedia cleaned leads whose title is a top-{n} wordform",
                version,
                url,
                top_stats[n],
                "articles",
                "Exact single-token title match. Multiword article titles are not in this cut.",
            )
        )
        rows.append(
            acc_row(
                "encyclopedia",
                f"Simple English Wikipedia top-{n} titles, cleaned lead truncated to 400 characters",
                version,
                url,
                trunc_stats[n],
                "articles",
                "Pruning candidate: frequency cutoff plus a hard character cap.",
            )
        )
    return {
        "articles": articles,
        "redirects": redirects,
        "wikitext_bytes": wikitext_bytes,
        "lead_raw_bytes": lead_raw_bytes,
        "lead_clean_bytes": lead_clean_bytes,
        "title_bytes": title_bytes,
        "distributed_bytes": path.stat().st_size,
        "cleaned_jsonl": all_stats,
        "top": top_stats,
        "trunc": trunc_stats,
        "pin": file_pin(path),
        "xml_bytes_seen_note": raw_xml_bytes,
    }


def measure_wikivoyage(rows: list):
    listing = http_json(
        "https://en.wikivoyage.org/w/api.php",
        {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": "Category:Phrasebooks",
            "cmlimit": "500",
            "format": "json",
            "formatversion": "2",
        },
    )
    members = listing.get("query", {}).get("categorymembers", [])
    titles = [m["title"] for m in members if m.get("title")]
    raw_bytes = 0
    pages = 0
    pipe_rows = 0
    acc = Acc()
    english = None
    for i in range(0, len(titles), 8):
        batch = titles[i : i + 8]
        if i % 40 == 0:
            print(f"wikivoyage {i}/{len(titles)}", file=sys.stderr)
        data = http_json(
            "https://en.wikivoyage.org/w/api.php",
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "titles": "|".join(batch),
                "format": "json",
                "formatversion": "2",
            },
        )
        for page in data.get("query", {}).get("pages", []):
            revs = page.get("revisions") or []
            if not revs:
                continue
            content = ((revs[0].get("slots") or {}).get("main") or {}).get("content") or ""
            pages += 1
            raw = content.encode("utf-8")
            raw_bytes += len(raw)
            pipe_rows += sum(1 for ln in content.splitlines() if "||" in ln)
            title = page.get("title") or ""
            acc.add_obj({"l": "phr", "src": "wikivoyage", "t": title, "x": content})
            if title == "English phrasebook":
                english = content.encode("utf-8")
        time.sleep(0.1)
    stats = acc.finish()
    url = "https://en.wikivoyage.org/wiki/Category:Phrasebooks"
    version = f"MediaWiki API categorymembers of Category:Phrasebooks on {utc_now()}"
    rows.append(
        {
            "layer": "phrasebook",
            "source": "English Wikivoyage phrasebook pages (raw wikitext)",
            "version": version,
            "url": url,
            "entries": pages,
            "entry_unit": "phrasebook pages fetched",
            "raw_bytes": raw_bytes,
            "category_members": len(titles),
            "table_lines_with_double_pipe": pipe_rows,
            "our_jsonl_bytes": stats["jsonl_bytes"],
            "our_jsonl_gzip6": stats["gzip6"],
            "our_jsonl_zstd3": stats["zstd3"],
            "our_jsonl_xz1": stats["xz1"],
            "gzip6": stats["gzip6"],
            "xz_bytes": stats.get("xz1"),
            "xz_level": "xz-1" if stats.get("xz1") is not None else None,
            "zstd_bytes": stats.get("zstd3"),
            "zstd_level": "zstd-3" if stats.get("zstd3") is not None else None,
            "estimated": False,
            "notes": (
                "Raw wikitext includes travel prose, not only phrase tables. "
                f"Lines containing '||' (a rough table-row count): {pipe_rows}. "
                "The full enwikivoyage articles dump was not downloaded; this is the phrasebook category only."
            ),
        }
    )
    if english is not None:
        eng_comp = compress_bytes(english)
        rows.append(
            {
                "layer": "phrasebook",
                "source": "English Wikivoyage page 'English phrasebook' only",
                "version": version,
                "url": "https://en.wikivoyage.org/wiki/English_phrasebook",
                "entries": 1,
                "entry_unit": "page",
                "raw_bytes": len(english),
                "gzip6": eng_comp["gzip6"],
                "xz_bytes": eng_comp.get("xz9") if eng_comp.get("xz9") is not None else eng_comp["xz1"],
                "xz_level": "xz-9" if eng_comp.get("xz9") is not None else "xz-1",
                "zstd_bytes": eng_comp.get("zstd19") if eng_comp.get("zstd19") is not None else eng_comp["zstd3"],
                "zstd_level": "zstd-19" if eng_comp.get("zstd19") is not None else "zstd-3",
                "our_jsonl_bytes": len(english),
                "our_jsonl_gzip6": eng_comp["gzip6"],
                "estimated": False,
                "notes": "One page. Useful as a lower bound for 'a phrasebook', not for multilingual coverage.",
            }
        )
    return {"pages": pages, "category_members": len(titles), "raw_bytes": raw_bytes, "pipe_rows": pipe_rows, "our": stats}


def measure_enwiki_descriptions(words, rows: list):
    """Short descriptions and intro extracts for the top 20k frequency wordforms."""
    queried = words[:20000]
    buckets = {
        5000: _empty_wiki_bucket(),
        20000: _empty_wiki_bucket(),
    }
    desc_src = Counter()
    for i in range(0, len(queried), 20):
        batch = [w for w, _ in queried[i : i + 20]]
        if i % 500 == 0:
            print(f"enwiki api {i}/{len(queried)}", file=sys.stderr)
        data = http_json(
            "https://en.wikipedia.org/w/api.php",
            {
                "action": "query",
                "prop": "extracts|description|pageprops",
                "ppprop": "wikibase_item",
                "exintro": "1",
                "explaintext": "1",
                "redirects": "1",
                "titles": "|".join(batch),
                "format": "json",
                "formatversion": "2",
                "maxlag": "5",
            },
        )
        pages = {p.get("title", "").lower(): p for p in data.get("query", {}).get("pages", [])}
        # redirects map 'from' -> 'to'
        for redir in data.get("query", {}).get("redirects", []) or []:
            src = (redir.get("from") or "").lower()
            dst = (redir.get("to") or "").lower()
            if src and dst and dst in pages and src not in pages:
                pages[src] = pages[dst]
        for offset, (word, _count) in enumerate(queried[i : i + 20], start=i):
            page = pages.get(word.lower())
            for cutoff in (5000, 20000):
                if offset >= cutoff:
                    continue
                bucket = buckets[cutoff]
                bucket["queried"] += 1
                if not page or page.get("missing"):
                    bucket["missing"] += 1
                    continue
                bucket["resolved"] += 1
                desc = page.get("description") or ""
                extract = page.get("extract") or ""
                src = page.get("descriptionsource") or ""
                if desc:
                    bucket["desc_n"] += 1
                    bucket["desc_bytes"] += len(desc.encode("utf-8"))
                    bucket["desc_acc"].add_obj(
                        {
                            "l": "enc",
                            "src": "enwiki-short-desc",
                            "w": word,
                            "q": (page.get("pageprops") or {}).get("wikibase_item"),
                            "d": desc,
                            "origin": src,
                        }
                    )
                    if cutoff == 20000:
                        desc_src[src] += 1
                if extract:
                    bucket["extract_n"] += 1
                    bucket["extract_bytes"] += len(extract.encode("utf-8"))
                    bucket["extract_acc"].add_obj(
                        {"l": "enc", "src": "enwiki-intro", "w": word, "x": extract}
                    )
                    trunc = extract[:300]
                    bucket["trunc_bytes"] += len(trunc.encode("utf-8"))
                    bucket["trunc_acc"].add_obj(
                        {"l": "enc", "src": "enwiki-intro-300", "w": word, "x": trunc}
                    )
        time.sleep(0.05)
    out_buckets = {}
    version = f"English Wikipedia API extracts+description queried {utc_now()} for FrequencyWords top 20k"
    url = "https://en.wikipedia.org/w/api.php"
    for cutoff, bucket in buckets.items():
        finished = {
            "queried": bucket["queried"],
            "resolved": bucket["resolved"],
            "missing": bucket["missing"],
            "desc_n": bucket["desc_n"],
            "desc_bytes": bucket["desc_bytes"],
            "extract_n": bucket["extract_n"],
            "extract_bytes": bucket["extract_bytes"],
            "trunc_bytes": bucket["trunc_bytes"],
            "desc": bucket["desc_acc"].finish(),
            "extract": bucket["extract_acc"].finish(),
            "trunc": bucket["trunc_acc"].finish(),
        }
        out_buckets[str(cutoff)] = finished
        rows.append(
            acc_row(
                "encyclopedia",
                f"English Wikipedia short descriptions for top-{cutoff} wordforms that resolve",
                version,
                url,
                finished["desc"],
                "descriptions",
                (
                    f"Queried {finished['queried']}, resolved {finished['resolved']}, missing {finished['missing']}. "
                    f"Plain description text bytes {finished['desc_bytes']}. "
                    "descriptionsource is whatever the API returns (local or central/Wikidata); not all rows are Wikidata."
                ),
            )
        )
        rows.append(
            acc_row(
                "encyclopedia",
                f"English Wikipedia intro extracts for top-{cutoff} wordforms that resolve",
                version,
                url,
                finished["extract"],
                "intros",
                f"Plain intro text bytes {finished['extract_bytes']}. This is much closer to an encyclopedia article than the short description.",
            )
        )
        rows.append(
            acc_row(
                "encyclopedia",
                f"English Wikipedia intros for top-{cutoff}, truncated to 300 characters",
                version,
                url,
                finished["trunc"],
                "intros",
                f"Plain truncated text bytes {finished['trunc_bytes']}.",
            )
        )
    out_buckets["descriptionsource_top20k"] = dict(desc_src)
    return out_buckets


def _empty_wiki_bucket():
    return {
        "queried": 0,
        "resolved": 0,
        "missing": 0,
        "desc_n": 0,
        "desc_bytes": 0,
        "extract_n": 0,
        "extract_bytes": 0,
        "trunc_bytes": 0,
        "desc_acc": Acc(),
        "extract_acc": Acc(),
        "trunc_acc": Acc(),
    }


def measure_wikidata_head(rows: list):
    info = head_info(WIKIDATA_BZ2)
    rows.append(
        {
            "layer": "encyclopedia",
            "source": "Wikidata entity dump latest-all.json.bz2",
            "version": f"HEAD at {utc_now()}; Last-Modified {info.get('last_modified')}",
            "url": WIKIDATA_BZ2,
            "entries": None,
            "entry_unit": "not counted (dump not downloaded)",
            "raw_bytes": None,
            "distributed_bytes": info.get("content_length"),
            "distributed_codec": "bz2",
            "our_jsonl_bytes": None,
            "estimated": False,
            "notes": (
                "Compressed size is the Content-Length from HEAD. "
                "Uncompressed size and entry count were NOT measured: the file is about 97 GiB compressed "
                "and was not downloaded. Do not treat any uncompressed figure as known."
            ),
        }
    )
    return info


def pick_stat(sources, key, path):
    node = sources.get(key) or {}
    cur = node
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def build_stacks(sources: dict) -> dict:
    """Explicit sums. These do not add alternative dictionaries together."""

    def add(parts):
        total = 0
        missing = []
        used = []
        for label, value in parts:
            if value is None:
                missing.append(label)
            else:
                total += int(value)
                used.append({"label": label, "bytes": int(value)})
        return {"bytes": total if not missing else None, "missing": missing, "parts": used, "estimated": False}

    stacks = {
        "rules_only": add(
            [
                ("nrl eng_to_ipa.json raw", pick_stat(sources, "nrl_eng_to_ipa", "pin.bytes")),
                ("espeak en_rules raw", pick_stat(sources, "espeak_en_rules", "pin.bytes")),
                ("espeak en_list raw", pick_stat(sources, "espeak_en_list", "pin.bytes")),
            ]
        ),
        "full_projected_one_source_each_uncompressed": add(
            [
                ("espeak en_rules+en_list raw", (pick_stat(sources, "espeak_en_rules", "pin.bytes") or 0)
                    + (pick_stat(sources, "espeak_en_list", "pin.bytes") or 0)
                    if pick_stat(sources, "espeak_en_rules", "pin.bytes") is not None
                    and pick_stat(sources, "espeak_en_list", "pin.bytes") is not None
                    else None),
                ("wiktextract all-gloss JSONL", pick_stat(sources, "wiktextract", "all_gloss.jsonl_bytes")),
                ("wikivoyage phrasebook wikitext", pick_stat(sources, "wikivoyage", "raw_bytes")),
                ("moby thesaurus raw", pick_stat(sources, "moby", "pin.bytes")),
                ("conceptnet en-en JSONL", pick_stat(sources, "conceptnet", "subsets.en_en_all.jsonl_bytes")),
                ("simplewiki cleaned lead text", pick_stat(sources, "simplewiki", "lead_clean_bytes")),
            ]
        ),
        "full_lossless_distributed_compressed": add(
            [
                ("espeak rules+list raw", (pick_stat(sources, "espeak_en_rules", "pin.bytes") or 0)
                    + (pick_stat(sources, "espeak_en_list", "pin.bytes") or 0)
                    if pick_stat(sources, "espeak_en_rules", "pin.bytes") is not None
                    else None),
                ("wiktextract gzip", pick_stat(sources, "wiktextract", "distributed_bytes")),
                ("moby raw", pick_stat(sources, "moby", "pin.bytes")),
                ("conceptnet gzip", pick_stat(sources, "conceptnet", "distributed_bytes")),
                ("simplewiki bz2", pick_stat(sources, "simplewiki", "distributed_bytes")),
                ("wikivoyage raw wikitext", pick_stat(sources, "wikivoyage", "raw_bytes")),
            ]
        ),
        "pruned_top5k_uncompressed_jsonl": add(
            [
                ("nrl rules raw", pick_stat(sources, "nrl_eng_to_ipa", "pin.bytes")),
                ("wiktextract top5k first gloss JSONL", pick_stat(sources, "wiktextract", "top_first.5000.jsonl_bytes")),
                ("moby top5k JSONL", pick_stat(sources, "moby", "topn.5000.jsonl_bytes")),
                ("conceptnet core4 top5k JSONL", pick_stat(sources, "conceptnet", "subsets.en_en_core4_top5k.jsonl_bytes")),
                ("enwiki short descriptions top5k JSONL", pick_stat(sources, "enwiki", "5000.desc.jsonl_bytes")),
            ]
        ),
        "pruned_top5k_gzip6": add(
            [
                ("nrl rules file gzip6", pick_stat(sources, "nrl_eng_to_ipa", "recompress.gzip6")),
                ("wiktextract top5k first gloss gzip6", pick_stat(sources, "wiktextract", "top_first.5000.gzip6")),
                ("moby top5k gzip6", pick_stat(sources, "moby", "topn.5000.gzip6")),
                ("conceptnet core4 top5k gzip6", pick_stat(sources, "conceptnet", "subsets.en_en_core4_top5k.gzip6")),
                ("enwiki short descriptions top5k gzip6", pick_stat(sources, "enwiki", "5000.desc.gzip6")),
            ]
        ),
    }
    # Fix rules_only if pins missing: leave as computed.
    stacks["notes"] = (
        "Stacks are explicit sums of one representation per layer. "
        "They do not add WordNet+GCIDE+Webster+Wiktextract together. "
        "full_projected uses gloss/lead/edge projections. "
        "full_lossless_distributed_compressed uses the files as published (gzip/bz2/raw) and still omits the Wikidata dump."
    )
    return stacks


def render_markdown(rows: list, stacks: dict, meta: dict) -> str:
    headers = [
        "layer",
        "source",
        "entries",
        "raw bytes",
        "gzip-6",
        "xz",
        "zstd",
        "our-format bytes",
        "our-format gzip-6",
        "estimated?",
        "notes",
    ]
    lines = [
        "# Size estimate",
        "",
        f"Measured at {meta['measured_at_utc']} on commit `{meta['git_head']}`"
        + (" (dirty worktree)" if meta.get("git_dirty") else "")
        + f". Script sha256 `{meta['script_sha256']}`.",
        "",
        "Exact integers are bytes. Human units are binary (1024). "
        "A blank compression cell means that pass was not run. "
        "`our-format` is pslm-jsonl-v0 unless the notes say interned TSV.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        cells = [
            row.get("layer") or "",
            (row.get("source") or "").replace("|", "/"),
            "" if row.get("entries") is None else f"{row['entries']} {row.get('entry_unit') or ''}".strip(),
            _cell_bytes(row.get("raw_bytes")),
            _cell_bytes(row.get("gzip6")),
            _cell_bytes(row.get("xz_bytes")),
            _cell_bytes(row.get("zstd_bytes")),
            _cell_bytes(row.get("our_jsonl_bytes")),
            _cell_bytes(row.get("our_jsonl_gzip6")),
            "yes" if row.get("estimated") else "no",
            (row.get("notes") or "").replace("|", "/").replace("\n", " "),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Explicit stack sums", ""])
    lines.append("These sums are not a total of every row above. Adding every row would triple-count dictionaries.")
    lines.append("")
    for name, stack in stacks.items():
        if name == "notes":
            continue
        lines.append(f"### {name}")
        lines.append("")
        if stack.get("bytes") is None:
            lines.append(f"Incomplete. Missing: {', '.join(stack.get('missing') or [])}.")
        else:
            lines.append(f"**{stack['bytes']} bytes** ({human(stack['bytes'])}).")
        lines.append("")
        for part in stack.get("parts") or []:
            lines.append(f"- {part['label']}: {part['bytes']} ({human(part['bytes'])})")
        lines.append("")
    lines.append(stacks.get("notes") or "")
    lines.append("")
    return "\n".join(lines)


def _cell_bytes(value):
    if value is None:
        return ""
    return f"{int(value)} ({human(value)})"


def append_jsonl(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if "\n" in line:
        raise ValueError("log record must be one line")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure symbolic-LM layer sizes from public sources")
    parser.add_argument(
        "--cache",
        default=os.environ.get("PSLM_SIZE_CACHE", str(Path.home() / ".cache" / "pslm-size-measure")),
    )
    parser.add_argument("--log", default="benchmarks/size_measurements.jsonl")
    parser.add_argument("--markdown", default="", help="If set, also write this markdown path")
    parser.add_argument("--skip-api", action="store_true")
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args(argv)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    wanted = set(args.only)
    print(f"cache {cache}", file=sys.stderr)

    files = {}
    for key in SOURCES:
        if wanted and key not in wanted and key != "freq_en_full":
            # freq is needed by almost every cut; download it whenever any layer runs
            if wanted and key == "freq_en_full":
                pass
        files[key] = ensure_download(cache, key)
        print(f"have {key} {files[key].stat().st_size}", file=sys.stderr)

    words, vocabs, cutoffs = load_freq(files["freq_en_full"])
    rows: list = []
    sources = {}

    def run(key, fn):
        if wanted and key not in wanted:
            return
        print(f"measure {key}", file=sys.stderr)
        sources[key] = fn()

    run("nrl_eng_to_ipa", lambda: measure_nrl(files["nrl_eng_to_ipa"], rows))
    run("nrl_trans_sno", lambda: measure_trans(files["nrl_trans_sno"], rows))
    run("nrl_rsynth_c", lambda: measure_rsynth(files["nrl_rsynth_c"], rows))
    run("espeak_en_rules", lambda: measure_espeak_rules(files["espeak_en_rules"], rows))
    run("espeak_en_list", lambda: measure_espeak_list(files["espeak_en_list"], rows))
    run("cmudict", lambda: measure_cmudict(files["cmudict"], rows))
    run("wordnet", lambda: measure_wordnet(files["wordnet"], vocabs, rows))
    run("gcide", lambda: measure_gcide(files["gcide"], vocabs, rows))
    run("webster", lambda: measure_webster(files["webster"], vocabs, rows))
    run("moby", lambda: measure_moby(files["moby"], vocabs, rows))
    run("roget", lambda: measure_roget(files["roget"], rows))
    run("tatoeba", lambda: measure_tatoeba(files["tatoeba"], vocabs, rows))
    run("conceptnet", lambda: measure_conceptnet(files["conceptnet"], vocabs, rows))
    run("wiktextract", lambda: measure_wiktextract(files["wiktextract"], vocabs, rows))
    run("simplewiki", lambda: measure_simplewiki(files["simplewiki"], vocabs, rows))
    if not args.skip_api and (not wanted or "wikivoyage" in wanted):
        print("measure wikivoyage", file=sys.stderr)
        sources["wikivoyage"] = measure_wikivoyage(rows)
    if not args.skip_api and (not wanted or "enwiki" in wanted):
        print("measure enwiki descriptions", file=sys.stderr)
        sources["enwiki"] = measure_enwiki_descriptions(words, rows)
    if not wanted or "wikidata" in wanted:
        print("measure wikidata HEAD", file=sys.stderr)
        sources["wikidata_head"] = measure_wikidata_head(rows)

    stacks = build_stacks(sources)
    script_bytes = Path(__file__).read_bytes()
    meta = {
        "measured_at_utc": utc_now(),
        "git_head": git_info(repo)["head"],
        "git_dirty": git_info(repo)["dirty"],
        "git_branch": git_info(repo)["branch"],
        "script_sha256": sha256_bytes(script_bytes),
        "host": host_info(),
        "frequency": {
            "source": "hermitdave/FrequencyWords content/2018/en/en_full.txt",
            "url": SOURCES["freq_en_full"]["url"],
            "sha256": sha256_file(files["freq_en_full"]),
            "filter": "lowercase tokens matching [a-z]+(?:'[a-z]+)? in file order (already frequency-sorted)",
            "cutoffs": cutoffs,
            "kept_wordforms": len(words),
        },
        "format": {
            "name": "pslm-jsonl-v0",
            "keys": "l, src, plus layer fields (w/g/p/s/r/o/t/x/rule)",
            "lossless": False,
        },
    }
    record = {
        "kind": "size-measurement",
        "meta": meta,
        "sources": sources,
        "rows": rows,
        "stacks": stacks,
        "limitations": [
            "FrequencyWords 2018 English is an OpenSubtitles-derived wordform list, not lemmas and not Wikipedia page-view rank.",
            "Top-N cuts are exact single-token matches. Multiword dictionary entries, concepts, and article titles are excluded.",
            "pslm-jsonl-v0 drops upstream fields (Wiktextract etymologies, ConceptNet weights and provenance, wiki markup).",
            "Wikidata latest-all.json.bz2 was sized with HTTP Content-Length only. It was not downloaded or decompressed.",
            "Simple English Wikipedia abstract dumps returned HTTP 404. Leads were cut from pages-articles XML.",
            "eSpeak-ng en_rules are not the 1976 NRL rules. Both are reported.",
            "gzip-6, zstd-3, and xz-1 are the default levels. zstd-19 and xz-9 run only for payloads <= 2 MiB. xz is skipped after a 32 MiB streaming spill.",
            "Webster headwords are detected heuristically. GCIDE glosses are the <def> elements only.",
            "Wikivoyage sizes are raw phrasebook-page wikitext from the live API, not a normalized phrase table.",
            "Tatoeba has no frequency column here. Short-sentence and closed-vocabulary subsets are filters, not popularity ranks.",
            "No upstream corpus is committed to the git repository.",
        ],
    }
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = repo / log_path
    cache_record = cache / "last_record.json"
    cache_record.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    append_jsonl(log_path, record)
    print(f"appended {log_path}", file=sys.stderr)
    if args.markdown:
        md_path = Path(args.markdown)
        if not md_path.is_absolute():
            md_path = repo / md_path
        md_path.write_text(render_markdown(rows, stacks, meta), encoding="utf-8")
        print(f"wrote {md_path}", file=sys.stderr)
    # stdout: compact stack summary for the operator
    summary = {"measured_at_utc": meta["measured_at_utc"], "stacks": stacks, "rows": len(rows)}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
