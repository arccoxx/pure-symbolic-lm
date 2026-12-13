# A learning loop steering a logic circuit

Can a search loop that only sees a score find a correct logic circuit? A small, fully checkable test.

**Setup.** 30 NAND gates in a row, each reading two earlier signals. The target is 2-bit addition (4 inputs, 3 outputs). Every candidate is run on all 16 input rows, so a circuit scoring 48 of 48 is proved correct. Each run gets 200,000 circuit evaluations. 30 seeds.

| search | runs that found a correct adder | median evaluations when solved | best score when unsolved | gates used by the solutions |
|---|---|---|---|---|
| random search | 0 of 30 | | 37 to 40 of 48 | |
| evolution (keep a parent, try 4 mutated children) | 30 of 30 | 39,104 | | 14 to 21, median 18 |

A textbook hand design uses 14 NAND gates.

**What it shows**

- The loop works and guessing does not. With the same budget, random circuits never got past 40 of 48, and evolution solved it every time.
- The loop finds correct circuits, not small ones. Typical solutions use 18 gates against the textbook's 14. One run did reach 14. Nothing in the score rewards being small, so it has no reason to tidy up.
- The proof comes from the exhaustive check, not from the search. The search is a guesser; the 16-row test is what makes the answer certain. Each solved circuit is also re-checked by a separate, plain true/false evaluator.

**Limits**

- 16 rows can be checked exhaustively. A 32-bit adder has 2^64 rows and cannot, so at real sizes this needs either a proof or a design built from verified small parts.
- These are ideal gates. On a real chip, Adrian Thompson's 1996 experiment showed an evolved circuit can come to depend on physical quirks of one device and fail on another. A simulation cannot show that problem.
- One small target. Search cost grows quickly with the size of the function.

Run: `python3 side/evolvable-logic/evolve_nand.py` (standard library only, about two and a half minutes). Results are in `evolve_nand_results.json`.
