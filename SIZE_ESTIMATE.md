# Size estimate

Measured 2026-12-08T18:50:00Z on commit `fab0218bbe61766559e24d50ee3f78658de66b65` (clean tree). Script `scripts/measure_sizes.py`, sha256 `b84626b22ff32c4f` (full hash is in the log). Host: Intel Xeon, x86_64, 16 GiB RAM. The run is the first line of `benchmarks/size_measurements.jsonl`. Upstream corpora were cached outside the repo and are not committed.

## Verdict

**The "~1 MB encyclopedia / dictionary in kilobytes" claim does not hold for the public sources those layers actually are.** It holds only for the 1976 letter-to-sound rules, and for a heavily pruned slice of short descriptions.

- **Letter-to-sound rules are kilobytes.** The digitized NRL / Elovitz 1976 English-to-IPA table is 329 rules and **8,453 bytes** raw (2,048 bytes gzip-6, 1,914 bytes zstd-19, 2,032 bytes xz-9). eSpeak-ng 1.52.0 `en_rules` is larger but still small: 6,791 rule lines, **161,691 bytes** raw, 44,835 bytes gzip-6, 38,228 bytes xz-9. The exception list `en_list` is 5,383 entries, 102,671 bytes raw, 47,777 bytes gzip-6.
- **A pronouncing lexicon is not kilobytes.** CMUdict (`cmudict.dict`, sha256-pinned from `cmusphinx/cmudict` master) is **3,618,488 bytes** and 135,166 entries. That matches the usual "~3.5 MB" figure (3.45 MiB). gzip-6 of that file is 918,615 bytes. xz-1 was 875,296 bytes. xz-9 was not run (file is over 2 MiB).
- **A dictionary of definitions is not kilobytes.** The smallest measured top-5,000-wordform glossary with real definition text is Webster 1913 "defn-ish" lines: 3,389 headwords, **781,011 bytes** JSONL, 233,090 bytes gzip-6. Wiktextract first-gloss for the same cutoff is 15,865 word/part-of-speech rows, 1,868,282 bytes JSONL, 398,281 bytes gzip-6. WordNet 3.1 glosses for that cutoff are 3,488,717 bytes JSONL (777,501 gzip-6). GCIDE 0.54 is 2,746,626 bytes JSONL (912,204 gzip-6).
- **An encyclopedia is not 1 MB.** Simple English Wikipedia cleaned lead sections are **124,357,545 bytes** of text across 286,945 articles (about 119 MiB). The JSONL projection is 142,230,378 bytes, gzip-6 47,529,795. Full article wikitext is 1,073,645,886 bytes. The articles dump is 362,253,974 bytes bz2. Abstract dumps were not available (HTTP 404 for `simplewiki-latest-abstract.xml.gz`).
- **Wikidata is not 1 MB.** `latest-all.json.bz2` Content-Length on 2026-12-08 was **104,284,183,510 bytes** (97.12 GiB compressed, Last-Modified Tue, 08 Dec 2026 07:39:52 GMT). The file was not downloaded. Uncompressed size and entity count were **not measured** and are not estimated here.
- **Short descriptions of common wordforms can fit in 1 MB.** English Wikipedia short descriptions for the top 5,000 FrequencyWords 2018 wordforms: 4,834 descriptions, **172,925 bytes** of description text, 603,014 bytes JSONL, 94,950 bytes gzip-6. Every description the API returned was `descriptionsource=local` (18,825 of 18,825 at the top-20k cutoff). This is not a parse of the Wikidata dump.

## The full stack is over 10 MB

These are explicit one-source-per-layer sums. They do **not** add WordNet + GCIDE + Webster + Wiktextract together, and they still leave out the Wikidata dump.

| stack | bytes | what it is |
| --- | ---: | --- |
| Lossless published files, one source per layer | **1,426,025,191** | 1.33 GiB. eSpeak rules+list raw + Wiktextract gzip + Moby raw + ConceptNet gzip + Simple Wiki bz2 + Wikivoyage phrasebook wikitext |
| Projected text we would store, uncompressed | **585,077,947** | 558 MiB. eSpeak rules+list + Wiktextract gloss JSONL + Wikivoyage wikitext + Moby raw + ConceptNet English–English JSONL + Simple Wiki cleaned leads |
| Wikidata dump alone, compressed | **104,284,183,510** | 97.12 GiB bz2. Uncompressed: not measured |

A top-5,000 JSONL stack that still includes whole Moby synonym lists is **13,992,799 bytes** uncompressed (over 10 MB) and 3,301,164 bytes if you add the separate gzip-6 sizes. The gzip figure is a sum of per-file gzip sizes, which is an upper bound on one combined gzip, not a recompression of the concatenation.

## How the cuts were made

Frequency list: [hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords) `content/2018/en/en_full.txt` (OpenSubtitles-derived wordforms, not lemmas, not Wikipedia rank). Tokens kept only when they match `^[a-z]+(?:'[a-z]+)?$`.

| cutoff | last kept wordform | subtitle count |
| --- | --- | ---: |
| 5,000 | gwen | 6,813 |
| 20,000 | scoffing | 782 |
| 100,000 | svidrigailov | 35 |

A headword, concept, or title counts only on an exact single-token match. Multiword entries are excluded. That is why the tail of the "top 100k" is a name from subtitles, not a careful lemma list.

`pslm-jsonl-v0` is UTF-8 JSONL with sorted keys and no extra whitespace. It is a projection (short keys, dropped etymologies, weights, and provenance), not a lossless copy. Lossless size is the raw or distributed column.

Compression that was actually run: gzip-6, zstd-3, xz-1 on payloads held in memory; zstd-19 and xz-9 only at or under 2 MiB. xz was **not** run when a projection spilled past the 32 MiB in-memory cap. Those cells are blank, not guessed.

## Layer table

| layer | source, version, URL | entries | raw bytes | compressed bytes | our-format bytes | notes |
| --- | --- | ---: | ---: | --- | --- | --- |
| g2p rules | NRL / Elovitz 1976 via [eng_to_ipa.json](https://raw.githubusercontent.com/greg-kennedy/p5-NRL-TextToPhoneme/master/rules/eng_to_ipa.json) (master, sha256-pinned) | 329 rules | 8,453 | gzip-6 2,048; zstd-19 1,914; xz-9 2,032 | JSONL 22,206; gzip-6 2,418 | The rule file is already JSON. Wrapping each rule in our JSONL makes it larger. The raw file is the thing to store. |
| g2p rules | Same rules as SNOBOL, [TRANS.SNO](https://raw.githubusercontent.com/Lord-Nightmare/NRL_TextToPhonemes/master/snobol/TRANS.SNO) | 330 lines containing `=/` | 45,054 | gzip-6 10,891 | not built | Includes the SNOBOL program, not only the tables. |
| g2p rules | [rsynth english.c](https://raw.githubusercontent.com/rhdunn/rsynth/master/english.c) | 0 `=/` lines | 28,402 | gzip-6 6,459 | not built | Driver code. The rule strings are not in this file. |
| g2p rules | eSpeak-ng 1.52.0 [en_rules](https://raw.githubusercontent.com/espeak-ng/espeak-ng/1.52.0/dictsource/en_rules) | 6,791 rule lines | 161,691 | gzip-6 44,835; zstd-19 39,537; xz-9 38,228 | JSONL 495,972; gzip-6 47,625 | Not the 1976 NRL set. Also  directives and `.replace` maps in the raw file. GPL-3.0. |
| g2p exceptions | eSpeak-ng 1.52.0 [en_list](https://raw.githubusercontent.com/espeak-ng/espeak-ng/1.52.0/dictsource/en_list) | 5,383 | 102,671 | gzip-6 47,777; xz-9 43,120 | JSONL 398,759; gzip-6 54,057 | Consulted before the rules. |
| lexicon, not rules | [CMUdict](https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict) | 135,166 | 3,618,488 | gzip-6 918,615; xz-1 875,296; zstd-3 1,051,242 | JSONL 9,025,128; gzip-6 1,091,965 | Confirms the ~3.5 MB lexicon. xz-9 not run. |
| dictionary | [Wiktextract English](https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz), Last-Modified 2026-10-30 | 1,499,161 lines | 3,431,211,190 | distributed gzip **534,186,395** | gloss projection JSONL 217,890,205; gzip-6 40,424,812 | Lossless file was not recompressed with xz. 1,853,120 glosses. |
| dictionary | Wiktextract, top 5k wordforms, first gloss only | 15,865 | 1,868,282 JSONL | gzip-6 398,281; xz-1 359,472 | same JSONL | 15,865 rows because many wordforms have more than one part of speech. |
| dictionary | [WordNet 3.1](https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz) (dict tarball, 2012-02-27) | 117,791 synsets | 55,076,887 uncompressed tar; data.\* files 21,791,603 | distributed gzip 16,358,468 | gloss JSONL 20,079,106; gzip-6 4,923,753 | Top 5k gloss JSONL is 3,488,717 (gzip-6 777,501). |
| dictionary | [GCIDE 0.54](https://ftp.gnu.org/gnu/gcide/gcide-0.54.tar.xz) | 131,563 `<ent>` | CIDE text 58,834,998; `<def>` text 13,830,465 | distributed xz 14,803,080 | def JSONL 21,009,252; gzip-6 5,945,032 | Top 5k: 7,924 entries, JSONL 2,746,626, gzip-6 912,204. Etymology outside `<def>` is dropped. |
| dictionary | [Webster 1913, PG 29765](https://www.gutenberg.org/cache/epub/29765/pg29765.txt) (file dated 2026-11-12) | 99,036 headwords | 28,956,350 file; entry bodies 26,727,211; defn-ish text 8,362,471 | file gzip-6 10,657,937; xz-1 9,847,396; zstd-3 10,512,818 | full-entry JSONL 34,013,667; gzip-6 10,974,630 | Headwords are lines in capitals whose next line contains a pronunciation quote. Top 5k defn-ish JSONL 781,011; gzip-6 233,090; zstd-19 192,456. xz-9 not run. |
| phrasebook | [Wikivoyage Category:Phrasebooks](https://en.wikivoyage.org/wiki/Category:Phrasebooks), API at measurement time | 331 pages | 6,503,738 wikitext | JSONL gzip-6 2,215,754; xz-1 1,921,756 | JSONL 6,698,112 | Prose, not a clean phrase table. 2,563 lines contain `\|\|`. There is no page titled "English phrasebook" (API `missing` on a follow-up query the same day). |
| sentences, not a phrasebook | [Tatoeba English](https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2), Last-Modified 2026-12-05 | 2,042,529 | 109,021,707 text | distributed bz2 24,971,714 | JSONL 192,842,691; gzip-6 38,300,275 | No frequency column. 1–8 token subset is still 1,460,703 sentences. |
| thesaurus | [Moby Thesaurus II](https://www.gutenberg.org/files/3202/files/mthesaur.txt), PG 3202, 2025-08-23 | 30,260 roots; 2,550,514 comma fields | 24,853,275 | gzip-6 9,281,407; xz-1 7,420,980; zstd-3 7,790,277 | JSONL 31,406,774; gzip-6 9,997,524 | The raw CSV is denser than JSONL. Top 5k roots are still 6,965,469 bytes JSONL (gzip-6 2,395,661) because each list is long. |
| thesaurus | [Roget 1911 / roget13a.txt](https://www.gutenberg.org/files/3202/files/roget13a.txt) | 990 numbered heads | 1,575,309 | gzip-6 603,530; xz-9 489,848; zstd-19 500,519 | not converted | Prose categories. Synonym-pair count was not invented. |
| thesaurus | WordNet 3.1 pointer edges | 378,203 edges | JSONL 27,491,670 | gzip-6 2,389,790 | same JSONL | Synset groups for the top 5k: 18,237 synsets, JSONL 3,409,341, gzip-6 945,090. |
| ontology | [ConceptNet 5.7.0 assertions](https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz), 2019-07-03 | 34,074,917 rows | 10,157,160,611 CSV | distributed gzip **497,963,447** | not built for the multilingual file | English–English is 3,423,004 edges and 1,165,190 surfaces. |
| ontology | ConceptNet 5.7 English–English, all relations | 3,423,004 | JSONL 211,208,822 | gzip-6 23,731,281; zstd-3 24,525,429 | same JSONL | xz not run (over the 32 MiB spill cap). Weight, dataset, and license dropped. |
| ontology | ConceptNet English, IsA / PartOf / UsedFor / RelatedTo | 1,986,586 | JSONL 121,042,888 | gzip-6 13,591,905 | same JSONL | RelatedTo dominates the global file (9,130,311 rows of all languages). |
| ontology | Those four relations, both ends in the top 5k wordforms | 85,107 | JSONL 4,547,581; interned TSV **1,215,360** | JSONL gzip-6 410,224; interned gzip-6 **292,457**; interned xz-9 **203,228** | interned TSV is the compact our-format |  String table plus integer records. Top 20k core-four interned TSV is 3,415,097 bytes (gzip-6 865,239). |
| encyclopedia | [Simple English Wikipedia articles](https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2), Last-Modified 2026-12-02 | 286,945 non-redirect ns0; 116,297 redirects skipped | wikitext 1,073,645,886; raw leads 433,395,866; cleaned leads **124,357,545** | dump bz2 362,253,974; cleaned-lead JSONL gzip-6 47,529,795 | cleaned-lead JSONL 142,230,378 | Cleaner is lossy on nested templates. The byte count of its output is measured. Abstract dump URL 404. |
| encyclopedia | Simple Wiki cleaned leads whose title is a top-5k wordform | 2,008 | JSONL 1,527,846 | gzip-6 560,648 | same | 400-character cap: JSONL 767,380; gzip-6 274,685. |
| encyclopedia | English Wikipedia short descriptions, top 5k wordforms, API at 2026-12-08 | 4,834 descriptions; 4,843 pages resolved; 157 missing | description text 172,925 | JSONL gzip-6 94,950; zstd-19 70,831; xz-1 76,832 | JSONL 603,014 | `descriptionsource=local` for all of them. Intro extracts for the same cutoff are 3,558,295 bytes of text (JSONL 3,832,054; gzip-6 1,393,798), which is already over 1 MB. |
| encyclopedia | Wikidata `latest-all.json.bz2` | not counted | **not measured** | Content-Length 104,284,183,510 bz2 | not built | Not downloaded. No uncompressed estimate. |

### Totals

| total | bytes |  |
| --- | ---: | --- |
| Rules only (NRL file + eSpeak `en_rules` + `en_list`) | 272,815 | raw sum |
| Full lossless published stack above, Wikidata excluded | 1,426,025,191 | over 10 MB |
| Full projected stack, uncompressed | 585,077,947 | over 10 MB |
| Wikidata compressed dump, not included in the sums above | 104,284,183,510 | over 10 MB |

## Pruning that stays under 10 MB

All of these sizes were measured. The sums are arithmetic on those parts. A combined gzip would be at most the sum of the gzip-6 numbers, and probably smaller; that combined archive was not built.

Keep:

1. **NRL rule file as-is**, not a JSONL wrapper and not CMUdict. 8,453 bytes (gzip-6 2,048).
2. **Definitions at a frequency cutoff, first sense or defn-ish text only.** Webster top-5k defn-ish JSONL, 781,011 bytes (gzip-6 233,090). Do not ship Wiktextract's 3.43 GB JSONL.
3. **Short descriptions, not article bodies.** Top-5k Wikipedia descriptions, 603,014 bytes JSONL (gzip-6 94,950). If a real lead is required, the 400-character Simple Wiki cap for 2,008 matching titles is 767,380 bytes JSONL (gzip-6 274,685), still under 1 MB.
4. **Ontology: four relations, both endpoints in the top 5k, interned strings.** 85,107 edges, 1,215,360 bytes interned TSV (gzip-6 292,457, xz-9 203,228). That is 3.7× smaller than the same edges as JSONL (4,547,581 bytes) before compression, and still smaller after gzip (292,457 vs 410,224).
5. **Do not ship Moby lines if the budget is tight.** Top-5k roots still carry 6,965,469 bytes of synonym lists. WordNet synset groups for that cutoff are 3,409,341 bytes. Either one fits under 10 MB only if the other fat layers are already cut.
6. **Do not use Tatoeba as the phrasebook.** It is 109 MB of sentences. Wikivoyage's 331 phrasebook pages are 6.5 MB of wikitext and only 2,563 `||` lines. A sub-megabyte phrase table would be a curated extract of those rows; that extract was not built, so its size is not claimed.
7. **Relation whitelist and endpoint cutoff do the ontology pruning, not a hope about compression.** All-language ConceptNet is 34.1 million rows and 10.16 GB of CSV. English–English is 3.42 million edges. The four named relations are still 1.99 million English edges. Requiring both ends to be in the top 5k wordforms is what gets it to 85,107 edges.

Measured stack of (1)+(2)+(3)+(4), no Moby, no Tatoeba, no article bodies:

| part | uncompressed | gzip-6 |
| --- | ---: | ---: |
| NRL rules | 8,453 | 2,048 |
| Webster top-5k defn-ish JSONL | 781,011 | 233,090 |
| Wikipedia short descriptions, top 5k, JSONL | 603,014 | 94,950 |
| ConceptNet core four ∩ top 5k, interned TSV | 1,215,360 | 292,457 |
| **sum** | **2,607,838** | **622,545** (sum of gzips, not one archive) |

That is under 10 MB uncompressed and under 1 MB if each piece is gzip-6'd separately. Adding Moby's top-5k JSONL (6,965,469 bytes, gzip-6 2,395,661) raises the uncompressed sum to **9,573,307** bytes, still under 10 MB, and the gzip sum to 3,018,206. Swapping Webster for Wiktextract's top-5k first gloss (1,868,282 bytes) keeps the no-Moby stack at 3,695,109 bytes uncompressed.

## What was not measured

- Wikidata uncompressed bytes and entity counts.
- xz of projections larger than 32 MiB (ConceptNet English–English JSONL, full Wiktextract gloss JSONL, full Simple Wiki lead JSONL, Tatoeba JSONL).
- zstd-19 and xz-9 above 2 MiB.
- A cleaned phrase-only extract of Wikivoyage tables.
- Gzip of the concatenation of the pruned stack (only the sum of per-file gzips).
- Any figure produced by scaling a sample up to a full corpus. There are no such figures in this document.

## Reproduce

```bash
python3 scripts/measure_sizes.py --cache "${PSLM_SIZE_CACHE:-$HOME/.cache/pslm-size-measure}"
```

The script downloads into the cache, refuses to put those files in git, and appends one JSON object to `benchmarks/size_measurements.jsonl`. It does not rewrite earlier lines. `--markdown PATH` writes a wide table. `--skip-api` skips Wikivoyage and the English Wikipedia description queries. A second run appends another line; it does not replace the 2026-12-08T18:50:00Z record.
