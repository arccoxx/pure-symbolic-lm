# Symbols

The symbol table is finite. A formula is a composition of those symbols, so the set of formulas is not bounded by the size of the table. `forall x. P(x)` is not a row. It is the ids for `forall`, the letters, and the punctuation, in order. `data/symbols.json` is the machine-readable table (147 rows). `pslm/symbols.py` looks a row up by id, Unicode character, ASCII fallback, or LaTeX, and `tests/test_symbols.py` checks that all four names return the same id.

ASCII ids 0 through 127 are the codepoints. Logic symbols start at id 128. Control characters use a short spelling (`NUL`, `LF`, `DEL`) because the raw byte is not a readable fallback. Space is `SP`.

## ASCII 0-127

The grave accent (id 96) and the vertical line (id 124) are spelled out in this table so the row stays intact. `data/symbols.json` holds the raw characters.

| id | codepoint | unicode | name | ASCII fallback | LaTeX |
| ---: | --- | --- | --- | --- | --- |
| 0 | U+0000 | NUL | CONTROL NUL | `NUL` | `\texttt{NUL}` |
| 1 | U+0001 | SOH | CONTROL SOH | `SOH` | `\texttt{SOH}` |
| 2 | U+0002 | STX | CONTROL STX | `STX` | `\texttt{STX}` |
| 3 | U+0003 | ETX | CONTROL ETX | `ETX` | `\texttt{ETX}` |
| 4 | U+0004 | EOT | CONTROL EOT | `EOT` | `\texttt{EOT}` |
| 5 | U+0005 | ENQ | CONTROL ENQ | `ENQ` | `\texttt{ENQ}` |
| 6 | U+0006 | ACK | CONTROL ACK | `ACK` | `\texttt{ACK}` |
| 7 | U+0007 | BEL | CONTROL BEL | `BEL` | `\texttt{BEL}` |
| 8 | U+0008 | BS | CONTROL BS | `BS` | `\texttt{BS}` |
| 9 | U+0009 | HT | CONTROL HT | `HT` | `\texttt{HT}` |
| 10 | U+000A | LF | CONTROL LF | `LF` | `\texttt{LF}` |
| 11 | U+000B | VT | CONTROL VT | `VT` | `\texttt{VT}` |
| 12 | U+000C | FF | CONTROL FF | `FF` | `\texttt{FF}` |
| 13 | U+000D | CR | CONTROL CR | `CR` | `\texttt{CR}` |
| 14 | U+000E | SO | CONTROL SO | `SO` | `\texttt{SO}` |
| 15 | U+000F | SI | CONTROL SI | `SI` | `\texttt{SI}` |
| 16 | U+0010 | DLE | CONTROL DLE | `DLE` | `\texttt{DLE}` |
| 17 | U+0011 | DC1 | CONTROL DC1 | `DC1` | `\texttt{DC1}` |
| 18 | U+0012 | DC2 | CONTROL DC2 | `DC2` | `\texttt{DC2}` |
| 19 | U+0013 | DC3 | CONTROL DC3 | `DC3` | `\texttt{DC3}` |
| 20 | U+0014 | DC4 | CONTROL DC4 | `DC4` | `\texttt{DC4}` |
| 21 | U+0015 | NAK | CONTROL NAK | `NAK` | `\texttt{NAK}` |
| 22 | U+0016 | SYN | CONTROL SYN | `SYN` | `\texttt{SYN}` |
| 23 | U+0017 | ETB | CONTROL ETB | `ETB` | `\texttt{ETB}` |
| 24 | U+0018 | CAN | CONTROL CAN | `CAN` | `\texttt{CAN}` |
| 25 | U+0019 | EM | CONTROL EM | `EM` | `\texttt{EM}` |
| 26 | U+001A | SUB | CONTROL SUB | `SUB` | `\texttt{SUB}` |
| 27 | U+001B | ESC | CONTROL ESC | `ESC` | `\texttt{ESC}` |
| 28 | U+001C | FS | CONTROL FS | `FS` | `\texttt{FS}` |
| 29 | U+001D | GS | CONTROL GS | `GS` | `\texttt{GS}` |
| 30 | U+001E | RS | CONTROL RS | `RS` | `\texttt{RS}` |
| 31 | U+001F | US | CONTROL US | `US` | `\texttt{US}` |
| 32 | U+0020 |   | SPACE | `SP` | `\ ` |
| 33 | U+0021 | ! | EXCLAMATION MARK | `!` | `!` |
| 34 | U+0022 | " | QUOTATION MARK | `"` | `"` |
| 35 | U+0023 | # | NUMBER SIGN | `#` | `\#` |
| 36 | U+0024 | $ | DOLLAR SIGN | `$` | `\$` |
| 37 | U+0025 | % | PERCENT SIGN | `%` | `\%` |
| 38 | U+0026 | & | AMPERSAND | `&` | `\&` |
| 39 | U+0027 | ' | APOSTROPHE | `'` | `'` |
| 40 | U+0028 | ( | LEFT PARENTHESIS | `(` | `(` |
| 41 | U+0029 | ) | RIGHT PARENTHESIS | `)` | `)` |
| 42 | U+002A | * | ASTERISK | `*` | `*` |
| 43 | U+002B | + | PLUS SIGN | `+` | `+` |
| 44 | U+002C | , | COMMA | `,` | `,` |
| 45 | U+002D | - | HYPHEN-MINUS | `-` | `-` |
| 46 | U+002E | . | FULL STOP | `.` | `.` |
| 47 | U+002F | / | SOLIDUS | `/` | `/` |
| 48 | U+0030 | 0 | DIGIT ZERO | `0` | `0` |
| 49 | U+0031 | 1 | DIGIT ONE | `1` | `1` |
| 50 | U+0032 | 2 | DIGIT TWO | `2` | `2` |
| 51 | U+0033 | 3 | DIGIT THREE | `3` | `3` |
| 52 | U+0034 | 4 | DIGIT FOUR | `4` | `4` |
| 53 | U+0035 | 5 | DIGIT FIVE | `5` | `5` |
| 54 | U+0036 | 6 | DIGIT SIX | `6` | `6` |
| 55 | U+0037 | 7 | DIGIT SEVEN | `7` | `7` |
| 56 | U+0038 | 8 | DIGIT EIGHT | `8` | `8` |
| 57 | U+0039 | 9 | DIGIT NINE | `9` | `9` |
| 58 | U+003A | : | COLON | `:` | `:` |
| 59 | U+003B | ; | SEMICOLON | `;` | `;` |
| 60 | U+003C | < | LESS-THAN SIGN | `<` | `<` |
| 61 | U+003D | = | EQUALS SIGN | `=` | `=` |
| 62 | U+003E | > | GREATER-THAN SIGN | `>` | `>` |
| 63 | U+003F | ? | QUESTION MARK | `?` | `?` |
| 64 | U+0040 | @ | COMMERCIAL AT | `@` | `@` |
| 65 | U+0041 | A | LATIN CAPITAL LETTER A | `A` | `A` |
| 66 | U+0042 | B | LATIN CAPITAL LETTER B | `B` | `B` |
| 67 | U+0043 | C | LATIN CAPITAL LETTER C | `C` | `C` |
| 68 | U+0044 | D | LATIN CAPITAL LETTER D | `D` | `D` |
| 69 | U+0045 | E | LATIN CAPITAL LETTER E | `E` | `E` |
| 70 | U+0046 | F | LATIN CAPITAL LETTER F | `F` | `F` |
| 71 | U+0047 | G | LATIN CAPITAL LETTER G | `G` | `G` |
| 72 | U+0048 | H | LATIN CAPITAL LETTER H | `H` | `H` |
| 73 | U+0049 | I | LATIN CAPITAL LETTER I | `I` | `I` |
| 74 | U+004A | J | LATIN CAPITAL LETTER J | `J` | `J` |
| 75 | U+004B | K | LATIN CAPITAL LETTER K | `K` | `K` |
| 76 | U+004C | L | LATIN CAPITAL LETTER L | `L` | `L` |
| 77 | U+004D | M | LATIN CAPITAL LETTER M | `M` | `M` |
| 78 | U+004E | N | LATIN CAPITAL LETTER N | `N` | `N` |
| 79 | U+004F | O | LATIN CAPITAL LETTER O | `O` | `O` |
| 80 | U+0050 | P | LATIN CAPITAL LETTER P | `P` | `P` |
| 81 | U+0051 | Q | LATIN CAPITAL LETTER Q | `Q` | `Q` |
| 82 | U+0052 | R | LATIN CAPITAL LETTER R | `R` | `R` |
| 83 | U+0053 | S | LATIN CAPITAL LETTER S | `S` | `S` |
| 84 | U+0054 | T | LATIN CAPITAL LETTER T | `T` | `T` |
| 85 | U+0055 | U | LATIN CAPITAL LETTER U | `U` | `U` |
| 86 | U+0056 | V | LATIN CAPITAL LETTER V | `V` | `V` |
| 87 | U+0057 | W | LATIN CAPITAL LETTER W | `W` | `W` |
| 88 | U+0058 | X | LATIN CAPITAL LETTER X | `X` | `X` |
| 89 | U+0059 | Y | LATIN CAPITAL LETTER Y | `Y` | `Y` |
| 90 | U+005A | Z | LATIN CAPITAL LETTER Z | `Z` | `Z` |
| 91 | U+005B | [ | LEFT SQUARE BRACKET | `[` | `[` |
| 92 | U+005C | \ | REVERSE SOLIDUS | `\` | `\textbackslash` |
| 93 | U+005D | ] | RIGHT SQUARE BRACKET | `]` | `]` |
| 94 | U+005E | ^ | CIRCUMFLEX ACCENT | `^` | `\textasciicircum` |
| 95 | U+005F | _ | LOW LINE | `_` | `\_` |
| 96 | U+0060 | GRAVE | GRAVE ACCENT | GRAVE | GRAVE |
| 97 | U+0061 | a | LATIN SMALL LETTER A | `a` | `a` |
| 98 | U+0062 | b | LATIN SMALL LETTER B | `b` | `b` |
| 99 | U+0063 | c | LATIN SMALL LETTER C | `c` | `c` |
| 100 | U+0064 | d | LATIN SMALL LETTER D | `d` | `d` |
| 101 | U+0065 | e | LATIN SMALL LETTER E | `e` | `e` |
| 102 | U+0066 | f | LATIN SMALL LETTER F | `f` | `f` |
| 103 | U+0067 | g | LATIN SMALL LETTER G | `g` | `g` |
| 104 | U+0068 | h | LATIN SMALL LETTER H | `h` | `h` |
| 105 | U+0069 | i | LATIN SMALL LETTER I | `i` | `i` |
| 106 | U+006A | j | LATIN SMALL LETTER J | `j` | `j` |
| 107 | U+006B | k | LATIN SMALL LETTER K | `k` | `k` |
| 108 | U+006C | l | LATIN SMALL LETTER L | `l` | `l` |
| 109 | U+006D | m | LATIN SMALL LETTER M | `m` | `m` |
| 110 | U+006E | n | LATIN SMALL LETTER N | `n` | `n` |
| 111 | U+006F | o | LATIN SMALL LETTER O | `o` | `o` |
| 112 | U+0070 | p | LATIN SMALL LETTER P | `p` | `p` |
| 113 | U+0071 | q | LATIN SMALL LETTER Q | `q` | `q` |
| 114 | U+0072 | r | LATIN SMALL LETTER R | `r` | `r` |
| 115 | U+0073 | s | LATIN SMALL LETTER S | `s` | `s` |
| 116 | U+0074 | t | LATIN SMALL LETTER T | `t` | `t` |
| 117 | U+0075 | u | LATIN SMALL LETTER U | `u` | `u` |
| 118 | U+0076 | v | LATIN SMALL LETTER V | `v` | `v` |
| 119 | U+0077 | w | LATIN SMALL LETTER W | `w` | `w` |
| 120 | U+0078 | x | LATIN SMALL LETTER X | `x` | `x` |
| 121 | U+0079 | y | LATIN SMALL LETTER Y | `y` | `y` |
| 122 | U+007A | z | LATIN SMALL LETTER Z | `z` | `z` |
| 123 | U+007B | { | LEFT CURLY BRACKET | `{` | `\{` |
| 124 | U+007C | VERTICAL LINE | VERTICAL LINE | vertical-line | \| |
| 125 | U+007D | } | RIGHT CURLY BRACKET | `}` | `\}` |
| 126 | U+007E | ~ | TILDE | `~` | `\textasciitilde` |
| 127 | U+007F | DEL | DELETE | `DEL` | `\texttt{DEL}` |

## Logic symbols

Mathematical Operators (U+2200–U+22FF) contribute the quantifiers, connectives, and relations below. NOT SIGN is U+00AC, outside that block. Arrows are in the Arrows block. The temporal box and diamond used here are WHITE SQUARE (U+25A1) and WHITE DIAMOND (U+25C7). NEXT is WHITE CIRCLE (U+25CB).

UNTIL has no codepoint in Mathematical Operators. The table uses U+1D4B0 MATHEMATICAL SCRIPT CAPITAL U as the single character and `until` as the ASCII spelling. A formula can also write the keyword with ASCII letters; that spelling is a composition of the base layer, and the dedicated row exists so the operator has one id.

| id | codepoint | unicode | name | ASCII fallback | LaTeX |
| ---: | --- | --- | --- | --- | --- |
| 128 | U+2200 | ∀ | FOR ALL | `forall` | `\forall` |
| 129 | U+2203 | ∃ | THERE EXISTS | `exists` | `\exists` |
| 130 | U+2227 | ∧ | LOGICAL AND | `and` | `\land` |
| 131 | U+2228 | ∨ | LOGICAL OR | `or` | `\lor` |
| 132 | U+00AC | ¬ | NOT SIGN | `not` | `\neg` |
| 133 | U+2192 | → | RIGHTWARDS ARROW | `->` | `\to` |
| 134 | U+2190 | ← | LEFTWARDS ARROW | `<-` | `\leftarrow` |
| 135 | U+2194 | ↔ | LEFT RIGHT ARROW | `<->` | `\leftrightarrow` |
| 136 | U+21D2 | ⇒ | RIGHTWARDS DOUBLE ARROW | `=>` | `\Rightarrow` |
| 137 | U+22A2 | ⊢ | RIGHT TACK | `|-` | `\vdash` |
| 138 | U+22A8 | ⊨ | TRUE | `|=` | `\models` |
| 139 | U+2208 | ∈ | ELEMENT OF | `in` | `\in` |
| 140 | U+2209 | ∉ | NOT AN ELEMENT OF | `notin` | `\notin` |
| 141 | U+2261 | ≡ | IDENTICAL TO | `equiv` | `\equiv` |
| 142 | U+2260 | ≠ | NOT EQUAL TO | `neq` | `\neq` |
| 143 | U+25A1 | □ | WHITE SQUARE | `always` | `\Box` |
| 144 | U+25C7 | ◇ | WHITE DIAMOND | `eventually` | `\Diamond` |
| 145 | U+25CB | ○ | WHITE CIRCLE | `next` | `\bigcirc` |
| 146 | U+1D4B0 | 𝒰 | MATHEMATICAL SCRIPT CAPITAL U | `until` | `\until` |

## q and J

The comparison below was checked against [q syntax](https://code.kx.com/q/basics/syntax/) (the iterators section and the element list) and the J dictionary and primer: [Part I, primitives](https://www.jsoftware.com/help/dictionary/dict1.htm), [Ambivalence](https://www.jsoftware.com/help/dictionary/intro02.htm), [Verbs and Adverbs](https://www.jsoftware.com/help/dictionary/intro03.htm), [Forks](https://www.jsoftware.com/help/dictionary/intro05.htm), and [Hook](https://www.jsoftware.com/help/primer/hook.htm). [NuVoc](https://code.jsoftware.com/wiki/NuVoc) is the modern index of the same vocabulary. This client received HTTP 403 from `code.jsoftware.com`, so the J claims were read on `www.jsoftware.com`, which NuVoc points at.

Both languages keep a finite set of primitives and build new meanings by composition. That is the same tradeoff as this table.

What the current q page actually says:

- The elements include functions (operators, keywords, lambdas, extensions), data, and control words. q-SQL templates `select`, `exec`, `update`, and `delete` have their own syntax. Control words on that page are `if`, `do`, and `while`. Named keywords are real.
- "All the ASCII symbols have syntactic significance." Some are functions, some are nouns, some are iterators, some are punctuation.
- The postfix modifiers are documented as **iterators**, not adverbs. The tokens are `'`, `':`, `/`, `\`, `/:`, and `\:`. `'` `/` `\` are the three the short description usually names; the three pairs are part of the same table. A string of iterators composes left to right, as in `+\/:\:`.
- "The q operators are all binary functions. They inherit unary forms from k, denoted by a colon suffix, e.g. (`#:`). Use of these forms in q programs is deprecated." So the live operator set is not a monadic/dyadic overload. Unary use shows up on keywords (`til`) and on derived functions, and the old k unary forms are marked deprecated.

What the J texts say:

- A primitive is a single graphic or a graphic plus `.` or `:` inflections. The dictionary's example is `+.` for *or* and `+:` for *nor*.
- The same glyph is ambivalent: `-` subtracts with two arguments and negates with one (dictionary intro 2). That monadic/dyadic split belongs to J (and to the k forms q deprecated), not to current q operators.
- Adverbs take a verb and derive a verb (`+/` is insert or table). Conjunctions are the two-argument binders (bond, atop).
- A train of three verbs is a fork (intro 5). A train of two verbs is a hook. The primer writes `(f g) y` as `y f g y` and `x (f g) y` as `x f g y`.

So the short description needs three corrections. q's postfix forms `` ` ``, `/`, and `\` are iterators in the current manual, and the manual also lists `':`, `/:`, and `\:`. q's ASCII operators are binary; the monadic/dyadic overload is J's ambivalence. J's inflections, verbs, adverbs, conjunctions, forks, and hooks match the manuals.

Our table follows the shared half of that design: a fixed inventory (here including the logic characters and their ASCII spellings), and meanings that come from how the ids are composed. It does not give one glyph two valences. `and` is one id. A different valence would be a different row, or a composition, not a second meaning of the same id.
