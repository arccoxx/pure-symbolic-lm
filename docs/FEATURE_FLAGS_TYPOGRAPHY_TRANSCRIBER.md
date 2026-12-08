# Feature flags: typography and the transcriber layer

Design only. No flag is added to `pslm/settings.py`. No module is added. The frozen engine is not branched.

Two switches are specified here, `typography_generator` and `transcriber_layer`. Together with the existing `neural_layer_enabled` they are three independent toggles. Each defaults to off. Each can be on or off without the others. The discipline is the one `neural_layer_enabled` already has: the core does not read the flag, the optional code is imported only when the flag is on, and when the flag is off the bytes the caller receives are the bytes `Engine.answer` already returns.

The encoding rules those switches must obey are in [ENCODING_BASE.md](ENCODING_BASE.md). The halt, if a switch ever extends a table, is the fixed point in [CYBERNETIC_CORE.md](CYBERNETIC_CORE.md).

## The discipline, and the tests that would prove it

`pslm/api.py` computes the core first. If `neural_layer_enabled` is false it returns that object and does not import `pslm.neural`. If the flag is true it returns a wrapper whose `core` field is the same object. `pslm/core` does not import `pslm.settings`. These tests already lock that behavior:

- `FlagTests.test_flag_defaults_off_and_core_bytes_do_not_change` in `tests/test_symbolic.py`, which compares `canonical(off)` with `canonical(on["core"])`
- `HardCoreTests.test_core_output_bit_identical_when_flag_flips` and `HardCoreTests.test_neural_flag_defaults_off` in `tests/test_hard_core.py`
- `CoreTests.test_core_sources_do_not_import_neural_or_devices` in `tests/test_symbolic.py`
- `IsolationTests.test_optional_import_leaves_the_symbolic_core_bit_identical` in `tests/test_vendor_transcriptor.py`, which checks that importing the vendored transcriptor does not change `canonical(engine.answer("spelling-to-sound", "cat"))`

A future implementation of the two new flags would have to add tests of the same shape, and the tests above would have to keep passing. The new tests, named here and not written, would be:

1. `test_typography_generator_defaults_off` and `test_transcriber_layer_defaults_off`. A default `Settings()` has both false, as `test_neural_flag_defaults_off` does for the neural flag.
2. `test_core_sources_do_not_import_typography_or_transcriber`. An AST walk of `pslm/core`, in the style of `test_core_sources_do_not_import_neural_or_devices`, finds no import of a typography module, a transcriber runtime, or `pslm.settings`.
3. `test_flags_off_answer_is_the_engine_bytes`. With both new flags omitted, `canonical(answer("spelling-to-sound", "cat"))` equals `canonical(Engine.answer(...))`, and the same for the unknown phrase in `test_unknown_phrase_is_explicit`. After the call, `sys.modules` contains neither optional module. That is the import check in `test_flag_defaults_off_and_core_bytes_do_not_change`.
4. `test_core_field_bit_identical_when_either_flag_flips`. For each flag turned on alone, and for both on, the `core` field's canonical JSON equals the all-off answer. The flag may add a sibling key. It may not edit `core`. This is `test_core_output_bit_identical_when_flag_flips` extended to the new siblings.
5. `test_eight_combinations_keep_the_same_core_bytes`. All eight combinations of the three toggles, on one input that the current engine answers (`cat`) and one it refuses (`this phrase is not in the book`), produce the same `core` bytes. The neural wrapper's `output` stays the core output, as `test_all_three_substrates_run` already requires.
6. `test_transcriber_round_trip_is_injective_or_unknown`. Only when `transcriber_layer` is on. For every string in a fixed probe, `decode(encode(s)) == s`, distinct strings stay distinct, and a string the internal alphabet cannot represent yields `unknown` rather than a nearby string. The check is the finite round-trip in `ENCODING_BASE.md` section 4(b).
7. `test_typography_off_emits_no_path_data`. The all-off object has no `typography` key and no SVG path. Turning the other flags on does not create one unless `typography_generator` is on.

Until those tests exist, the flags do not exist. This note does not add them.

## 1. `typography_generator`

Default off.

Off, the caller receives the encoded text or symbol stream and nothing else. No outline, no stroke list, no font bytes, no SVG.

On, a sibling object carries glyphs derived from a stroke grammar for symbols the grammar actually defines. Two grammars are in scope, and both are generative programs, not font files:

- METAFONT-style: a pen, a path, and numeric parameters. The outline is the evaluation of that program (Knuth 1986).
- Hershey-style: a list of stroke polylines, the representation in Hershey's calligraphy report (Hershey 1967).

Realistic outputs, in the order a first implementation could actually emit:

- SVG path data, one `<path d="...">` per glyph, plus a JSON sidecar of glyph name, advance, and the internal symbol id. A filled outline uses cubic or quadratic curves. A Hershey stroke uses `L` segments only. This is the output that matches the grammar with the least extra machinery.
- The grammar source itself, as text: a `.mf`-like program or a list of polylines. That is the design record. The outline is what the interpreter produces from it.
- A minimal table, JSON or an SVG 1.1 font element, mapping glyph name to path and to a Unicode scalar when the symbol has one. A full OpenType font, with `GSUB`, `GPOS`, hinting, and a name table, is a later format. It is realistic only as a generated table for these glyphs. It is not realistic as a claim to be an existing family.

The glyphs are generated designs. They are not Times, Garamond, Computer Modern, STIX, or any other existing face. Those faces are data: control points or pen parameters somebody chose, plus a license. Computer Modern's parameters are published with TeX; using them is using that data, not deriving the face from a character code. Copying an outline out of a font file is reproduction, and many of those files are under licenses this repository does not grant. The flag does not do that. If the grammar has no program for a symbol, the typography sibling for that symbol is `unknown`. It does not borrow a glyph from a system font.

Whether a generated face would be readable or pleasant is speculative. The flag specifies a derivation, not a quality claim.

## 2. `transcriber_layer`

Default off.

Off, the core runs on the external encoding it runs on today: Python strings of the text the engine already accepts, which sit on the UTF-8/bytes floor once they are serialized. No encode step, no decode step, no internal alphabet in the trace.

On, a layer around the core works in an internal symbolic alphabet. Bytes cross the boundary in one direction on the way in and the other on the way out.

- Encode: external UTF-8 bytes to internal symbols, before the internal run.
- Decode: internal symbols to UTF-8 bytes, after the internal run.
- The frozen engine still runs, and its result is still stored under `core` with the bytes it has today. The tests in section 1 of this note read that field. The internal run is a sibling, `transcriber`. It is not a silent replacement of `core`.

The internal alphabet is self-generated only in the sense of [ENCODING_BASE.md](ENCODING_BASE.md): it may be extended by an append-only rewrite of the rewritable region. The kernel alphabet stays frozen. A proposed extension is installed only when the prior table round-trips, injectively, on every old symbol and every old code word. Otherwise the step is `unknown`. The self-description stays in `TTR1` bytes so the kernel can still read it. Halt is `table_{k+1}` byte-equal to `table_k` and the self-model matching the probe, or a step or size budget with status `unknown` and the trace. That is the cybernetic fixed point. Rice's theorem still says there is no general procedure that decides the rewriter will halt or will stay lossless for every future string (Rice 1953). The budget is mandatory. The finite round-trip is the part that is decidable.

On the image of the alphabet the engine already uses, decode(encode(s)) equals s, and the decoded output of the internal run equals `core["output"]`. If those two disagree, the layer returns `unknown`. It does not pick one. A string the internal alphabet cannot represent is `unknown`, not a substitution. New internal symbols that have no rule are `unknown`, which is the engine's existing abstention.

The internal alphabet is a parameter of size k, as in the encoding note. Growing it does not change the Chomsky tier of the machine that reads it.

## What each combination outputs

The three toggles are independent, so there are eight combinations. The four combinations of typography and transcriber are the body of the matrix. The neural flag adds a column. In every row the `core` object is the frozen answer, byte-identical to both flags off and neural off.

| typography | transcriber | neural | what the caller receives besides `core` |
| --- | --- | --- | --- |
| off | off | off | Nothing. The return value is `core` itself, as `answer` returns it today. |
| on | off | off | A `typography` sibling: SVG paths or stroke lists for symbols the grammar defines, and `unknown` for the others. No font of an existing family. |
| off | on | off | A `transcriber` sibling: the internal symbol sequence, the encode and decode maps, and the decoded text. For a string the current engine accepts, the decoded text equals `core["output"]`. |
| on | on | off | Both siblings. The stroke grammar is keyed by internal symbol ids. The external text is still the decode. A symbol with no grammar contributes `unknown` in `typography` and does not change the decoded text. |
| off | off | on | Today's neural wrapper: `core`, `neural`, and `output`. `output` equals the core output. `test_all_three_substrates_run` is this row. |
| on | off | on | The neural wrapper, plus `typography`. The ranker does not read outlines and cannot emit a string that is not in the core's candidate list. |
| off | on | on | The neural wrapper, plus `transcriber`. The ranker reads the frozen core's candidates, not the internal ids. The decoded text matches the neural-off transcriber row. |
| on | on | on | The neural wrapper, plus both siblings. Outlines, internal ids, and the ranker are three attachments. None of them rewrites `core`. |

When a layer cannot finish, its sibling is `unknown` and the trace says which gate failed: no grammar, round-trip failure, missing internal symbol, or budget. The core object stays. The caller can still read the frozen answer.

## 3. What is the most complete representation of all characters?

There isn't a closed one. A finite catalogue names the characters that have been assigned at a date. New scripts are still being added. The useful comparison is what each candidate actually is.

### Unicode, counted from unicode.org

The current publication on unicode.org is Version 18.0.0, announced 16 September 2026. The version page still carries a draft-status banner and also says this version supersedes previous versions. The repertoire figures below are the ones the character-count table and Chapter 1 state.

Unicode's own character-count table for 18.0 (https://www.unicode.org/versions/stats/charcountv18_0.html), and the release summary (https://www.unicode.org/versions/Unicode18.0.0/):

| code point type | count |
| --- | ---: |
| Graphic characters | 172,636 |
| Format characters | 172 |
| Graphic + format, the figure the announcement calls "characters" | 172,808 |
| Controls | 65 |
| Private use | 137,468 |
| Total assigned, including controls and private use | 310,341 |
| Surrogate code points | 2,048 |
| Noncharacters | 66 |
| Total designated | 312,455 |
| Reserved | 801,657 |

The announcement's sentence is: Unicode 18.0 adds 13,007 characters, for a total of 172,808. Chapter 1 of the 18.0 core specification repeats that the standard contains 172,808 characters. The band of roughly 150,000 to 160,000 matches graphic-plus-format in the previous version: Unicode 17.0's corresponding total is 159,801 (https://www.unicode.org/versions/stats/charcountv17_0.html). Version 18 moved past that band because of the 13,007 additions, including Jurchen, Seal, and Proto-Cuneiform numerals.

The code space is 17 planes, 0 through 16, each of 65,536 code points: 1,114,112. Chapter 1 states that capacity. Planes 15 and 16 and the BMP range U+E000–U+F8FF are private use. Chapter 1 gives 6,400 private-use code points in the BMP and 131,068 outside it, which sum to the table's 137,468. Private use is assigned as a type of code point and unassigned as a character: the standard does not name what those slots mean.

Unicode encodes abstract characters, not glyphs. Chapter 1 of Version 18.0 says font variants are explicitly not encoded, and that the standard does not encode logos or graphics. The design principle in section 2.2 is the same one earlier versions stated: a scalar value is a character, and the picture is a glyph in a font. UTF-8 (RFC 3629) is a bijection between those scalar values and a subset of byte strings. It is not a catalogue of outlines.

ISO/IEC 10646 is not a larger set sitting beside Unicode. Appendix C of Unicode 18.0 says Version 18.0 is synchronized with ISO/IEC 10646:2027, so repertoire, encoding, and names match at that version. Wikidata records characters and their code points as items. It is a database of facts about the standard, not another encoding, and it does not assign scalar values.

### LaTeX

LaTeX is a notation. A command such as `\alpha` or `\xrightarrow` is a macro that, given a font and a set of packages, produces a mark. It is not a code point, and the command name is not a stable identifier across packages: two packages can bind one name to two shapes.

Scott Pakin's *Comprehensive LaTeX Symbol List*, version 16.0, 12 April 2026, says in its abstract and in its build table that the document lists 25,731 symbols (CTAN `comprehensive`, `symbols-a4.pdf`). The previous edition, 15.0 of 3 January 2024, listed 20,323. The count is of commands and font samples the list was able to typeset, from 236 typefaces in the 16.0 README. It is not a count of Unicode characters. Some of those commands are composites (an accent on a base, a negated relation built from two pieces, a stretchable arrow with arguments). Some draw a glyph that has no scalar value at all and exists only as a slot in a particular font.

`unicode-math` is the package that maps a set of TeX math command names onto Unicode scalar values in the math blocks, so that a Unicode math font can draw them. The mapping is a finite table. It covers the commands the package defines, not all 25,731 rows of Pakin's list. STIX Two Math is a font: its `cmap` points Unicode math scalars at glyph ids in that file. Coverage of the math blocks is a property of that font's tables, and it does not add characters to Unicode. A LaTeX symbol with no scalar value is still a macro and a glyph id in somebody's font.

### Other candidates

- Font glyph ids. A glyph id is an index inside one font. The same number in another font is a different outline, or empty. The `cmap` is what joins a Unicode scalar to a glyph id, and it is per font. Glyph ids are the right layer for drawing. They are not a universal character set.
- SignWriting. Sutton SignWriting is a notation for sign languages. Unicode encodes a repertoire of it in the Sutton SignWriting block. That block is part of the 172,808, not a rival inventory of all the world's characters. The International SignWriting Alphabet is the notation's own symbol list. It is larger than one Unicode block in the sense that notation systems keep symbol variants, and it is not an encoding of Chinese, Arabic, or mathematics.
- A private-use agreement or an internal symbol. These name marks Unicode has not encoded, or has not encoded as a single scalar. They are complete only for the parties who share the agreement. They are not exchange with the rest of the world unless the agreement is published and the bytes are labeled as private.

No finite catalogue is closed. Unicode 17.0 added 4,803 characters and Unicode 18.0 added 13,007, including scripts that were not in the previous version. A list that claimed to be all characters forever would be false on the next release. Pakin's list grew from 20,323 to 25,731 between the 2024 and 2026 editions for the same reason: people add symbols.

### Recommendation

Unicode, at a named version, is the exchange floor. Today that version is 18.0.0, serialized as UTF-8, which is the interchange coding [ENCODING_BASE.md](ENCODING_BASE.md) already puts on the frozen byte floor. Abstract characters cross process boundaries. Glyphs do not.

A LaTeX and STIX-style symbol tier is an optional alphabet instance of size k, with k finite. Where a command has a scalar value, the instance stores that scalar. `unicode-math`'s table is the kind of map that belongs here, and STIX Two Math is one font that can draw the math scalars, not a second character set. Where a command has no scalar value, the instance stores an internal symbol, or a private-use scalar only when a named document assigns that slot. The exchange form of an internal symbol is not a pretence that Unicode assigned it. The coding between this alphabet and UTF-8 is the block code of the encoding note: for every k at least 2 the length factor is constant, and the Chomsky tier is the tier of the grammar. A flat command-to-scalar table is regular. A formula notation with unbounded nesting is context-free, because of the nesting, not because the symbol list is long. Context-sensitive and recursively enumerable stay refused.

The symbol tier may grow when Unicode publishes a new version, or when a command is added, only by an append-only rewrite that keeps every old code and round-trips the prior table. That is section 4 of the encoding note. The typography flag, if it is later turned on, draws the tier with a generated grammar. It does not trace the outlines in STIX or in Computer Modern.

Calling any of these inventories "all characters" would be speculative. The recommendation is a versioned exchange floor plus an explicit optional alphabet, not a claim of closure.

## Speculative claims

- That a METAFONT-like grammar shipped with this repository would be a good typeface. The flag only defines a derivation.
- That STIX Two Math, or any one font, covers every Unicode math scalar. That is a fact about a font version's `cmap`, to be read off that file, not a theorem.
- That an internal symbol chosen for a LaTeX command with no code point will be the scalar Unicode eventually assigns. It may not be. The internal symbol stays internal until a published scalar exists, and the old code keeps working.
- That turning the transcriber layer on changes benchmark accuracy. The frozen `core` bytes are required not to change. Any other effect would be a new appended benchmark row, and this note does not predict one.

## References

Hershey, A. V. (1967). *Calligraphy for Computers* (Report No. 2101). U.S. Naval Weapons Laboratory, Dahlgren.

Knuth, D. E. (1986). *The METAFONTbook*. Addison-Wesley.

Pakin, S. (2024). *The Comprehensive LaTeX Symbol List*, version 15.0, 3 January 2024. Lists 20,323 symbols. CTAN `comprehensive`.

Pakin, S. (2026). *The Comprehensive LaTeX Symbol List*, version 16.0, 12 April 2026. Lists 25,731 symbols. CTAN `comprehensive`, https://www.ctan.org/pkg/comprehensive.

Rice, H. G. (1953). Classes of recursively enumerable sets and their decision problems. *Transactions of the American Mathematical Society*, 74, 358–366.

Unicode Consortium. Unicode 17.0 character counts. https://www.unicode.org/versions/stats/charcountv17_0.html. Graphic + format = 159,801.

Unicode Consortium. *The Unicode Standard, Version 18.0.0* (2026). https://www.unicode.org/versions/Unicode18.0.0/. Announced 16 September 2026. Adds 13,007 characters, total 172,808.

Unicode Consortium. Unicode 18.0 character counts. https://www.unicode.org/versions/stats/charcountv18_0.html. Statistics index last updated 14 October 2026, https://www.unicode.org/versions/stats/.

Unicode Consortium. *The Unicode Standard, Version 18.0.0*, Chapter 1. States 172,808 characters, 1,114,112 code points, private-use sizes, and that font variants are not encoded. https://www.unicode.org/versions/Unicode18.0.0/core-spec/chapter-1/

Unicode Consortium. *The Unicode Standard, Version 18.0.0*, Appendix C. Synchronization with ISO/IEC 10646:2027. https://www.unicode.org/versions/Unicode18.0.0/core-spec/appendix-c/

Yergeau, F. (2003). UTF-8, a transformation format of ISO 10646 (RFC 3629).
