# A self-modeling cybernetic core

This is a design analysis. It specifies no code, and it does not change the engine, the benchmarks, or the vendored transducer. The transducer it refers to is the one in `vendor/transcriptor/`: a total deterministic Mealy machine, canonical encoding `TTR1`, composition that stays inside the regular tier.

## The MLP stays the baseline

The MLP is a mandated benchmark baseline. `pslm/baselines/mlp.py` calls it mandatory, and `pslm/neural/registry.py` refuses it as a substrate (`mlp` raises `KeyError`). The harness always scores it. Every other mode stores `accuracy_delta_vs_mlp` against that row. `benchmarks/results.jsonl` is append-only: `python3 -m pslm.bench --check-prefix` fails if the file no longer starts with the committed bytes. Old rows, including the v1 rows superseded by a later record, stay in the file.

A cybernetic core is a contender architecture. It is a proposed mode of the model, not a new origin for the scoreboard. Replacing the MLP would move the reference point and would change what every past delta means.

Handling, when and if the core is built:

- Leave every existing MLP row untouched. Keep scoring the MLP on future runs so new rows remain comparable to the frozen history.
- Add the cybernetic core as its own mode (a new `mode` value on appended rows), beside `symbolic`, the neural rankers, `retrieval`, and the tiny transformer.
- Keep reporting accuracy minus the MLP. The baseline is the baseline because it does not move.
- Do not register it by overwriting `symbolic`, and do not put the MLP into the substrate registry. The registry's refusal of the MLP is a separate fact from the benchmark's use of the MLP.

Until those rows exist, the cybernetic core is a design, and the MLP remains the reference point the log already uses.

## 1. Meta-states

A meta-state is a state that contains, as data, a description of the computation that is running. In the Mealy machine the ordinary state is an element of a finite set Q. A meta-state is a pair, or a larger tuple, whose components include an encoding of the table that is being applied: the current control state, the input seen so far, and `enc(T)`, the canonical bytes of the transition function itself.

That is the move Hofstadter named a strange loop. In *Gödel, Escher, Bach* the loop is a level crossing in which a description refers to the system that contains the description. *I Am a Strange Loop* presses the same idea: a symbol system that can represent its own activity. The mathematical version is older than the metaphor. Kleene's second recursion theorem (Kleene 1938) says that for every total computable function `f` there is an index `e` such that the partial function computed by `e` equals the partial function computed by `f(e)`. A program can be arranged so that it receives its own source, or its own index, as an argument. Quines are the visible case: a program that prints its own text. The name is Hofstadter's, after Quine's indirect sentence that talks about its own quotation. The existence proof is Kleene's, not a literary one. Rogers (1967) states the same fixed-point fact for acceptable numberings of the partial recursive functions.

Smith's 3-Lisp (Smith 1982, 1984) makes the tower explicit. A reflective procedure runs in a meta-level interpreter that is given the object-level continuation, environment, and expression as data, and can return a replacement for them. The tower is interpreters interpreting interpreters. Wand and Friedman (1988) showed that the apparently infinite tower has a finite non-reflective description: one interpreter that threads the continuation. Reflection, in that result, is a way of writing the program. It is still a program.

For this design, the reified table is not an extra sort of magic state. It is `T.to_bytes()` from the vendored encoder, carried on the input like any other string. The transition function has become a value. The machine that reads it is still a transducer, until and unless a later tier is actually built. Context-sensitive and recursively enumerable tiers in the vendored registry raise `NotImplementedError` on purpose. A meta-state does not silently promote the device into those tiers.

What the meta-state buys, at this stage, is the right to write a row whose input is "the current table" and whose output is a sentence about that table. Section 4 is the concrete shape of that sentence. The vendored registry already refuses the two tiers that would pretend otherwise: context-sensitive, which the upstream architecture does not run, and recursively enumerable, which that architecture names as the unrestricted Diophantine tier. Both raise `NotImplementedError`.

## 2. Is stack depth the same as logical order?

No. Stack depth counts description levels. Logical order counts what the quantifiers range over. The two hierarchies use similar pictures and answer different questions. A finite stack of finite-state machines stays finite-state. A finite stack of Turing machines stays Turing-computable. Neither stack, at any finite height, is a hypercomputer.

### Four arrangements

**(a) One self-referential loop.** A single transducer `T` whose input alphabet includes a quoted copy of `enc(T)`. The machine reads its own table as a string and emits a string. Kleene's theorem says some programs are fixed points of that kind of self-application. One finite table that does this is still one finite table. The loop is in the data, not in a second memory.

**(b) Object / meta.** Two tables. The object table maps ordinary inputs to ordinary outputs. The meta table reads `enc(object)` and emits a description: a predicted output, a proposed edit, a refusal. If both are Mealy machines, their composition is one Mealy machine. Elgot and Mezei (1965) proved that rational transductions are closed under composition. Mohri (1997) records the corresponding fact for subsequential transducers used in language processing: composition stays inside the same family.

**(c) Object / meta / meta-meta.** Three tables, each able to read an encoding of the one below. The same closure applies twice. The composed map is a finite transducer. Three levels of finite control do not allocate a stack, a tape, or a quantifier.

**(d) Four levels.** One more composition. The product of four finite state sets is finite. The product of four finite tables is a finite table. Section 2.4 answers the hypercomputer question for this case in particular.

### Order of logic and meta-level depth

Order of logic is about the variables.

- First-order quantification ranges over individuals, the elements of a domain.
- Second-order quantification also ranges over predicates of individuals, or equivalently over subsets of the domain.
- Third-order quantification ranges over predicates of those predicates: sets of sets of individuals.

Meta-level depth is about languages talking about languages.

- Tarski (1936; English text in Tarski 1956) showed that a sufficiently expressive language cannot contain its own truth predicate. The truth predicate for language L lives in a metalanguage. The hierarchy L0, L1, L2, … is a hierarchy of truth predicates, each one floor up.
- Russell (1908) blocks the self-application that produces the paradoxes by types. A predicate sits at a type above the things it applies to. It does not apply to itself.
- A reflective tower (Smith; Wand and Friedman) is a stack of interpreters. Level n+1 receives the state of level n as data. That is meta-level depth. It becomes a climb in logical order only when the semantics of level n+1 includes quantifiers over the predicates of level n.

These are easy to draw as the same staircase. They are not the same staircase. A truth predicate one floor up is a definitional constraint. A second-order quantifier is a claim about all subsets. A reflective interpreter one floor up is a program that has been handed a continuation. Closing a finite tower under composition is a theorem about transducers.

### Do three levels generate third-order predicates?

Only if each level quantifies over the predicates of the level below. That is a semantic condition, and it is not implied by there being three devices.

A Mealy level maps strings to strings. Reading `enc(T)` is reading a string. It is not ranging over all predicates of the level below, and it is not ranging over all sets of those predicates. Three such readings, composed, are one string function. Finite composition of finite-state levels stays finite-state, because the regular (rational) relations are closed under composition (Elgot and Mezei 1965). The composed object does not become a context-free language, a second-order theory, or a third-order theory.

A Tarskian reading is stricter and still does not yield third-order logic by mere stacking. A truth predicate for an object language is one predicate in the metalanguage. It quantifies over sentences only to the extent the metalanguage itself is allowed to. Putting a third interpreter on the stack adds another place to write "the sentence below is true". It adds a third-order quantifier only when that interpreter's logic is written to quantify over predicates of predicates. The design in section 4 does not do that. It compares finite strings.

### Does four make a hypercomputer?

No.

Hypercomputation, as the word is used by Copeland (2002; the devices go back further), means computing a function that no Turing machine computes. The known routes are extra mathematical resources, not an extra finite floor of the same machine:

- An oracle. Turing's o-machines (Turing 1939) are Turing machines with a primitive that answers membership questions for a fixed set, possibly a non-computable set. The arithmetical hierarchy (Kleene, and Post's degrees) classifies sets by how many such jumps you take. A jump is an oracle for the halting problem relative to the previous level. It is not a second copy of a finite automaton.
- Infinite time. Hamkins and Lewis (2000) define infinite-time Turing machines, which run for ordinal time and take limits at limit ordinals. A count of four steps is not an ordinal limit.
- Infinite precision, or a spacetime that lets an observer see an infinite computation finish. Blum, Shub, and Smale (1989) study computation over the reals, where a register can hold an arbitrary real. Siegelmann and Sontag (1995) show that neural nets with real weights, at arbitrary precision, can recognize non-recursive languages. Malament–Hogarth spacetimes (Hogarth 1992) are relativistic setups in which a computer can run forever while an observer receives the result in finite proper time. A fourth finite table has none of these.

Any finite stack of finite-state transducers is finite-state, by the closure already cited. Any finite stack of Turing machines is Turing-computable. A universal Turing machine simulates the tower by simulating each level in turn; the tower's description is part of the universal machine's finite input. Kleene's recursion theorem supplies a single index for a machine that simulates a hard-coded finite tower, including a tower whose top level is handed the indices of the levels below. Four levels are a small ordinary program.

The arithmetical truth set is a useful warning against a different confusion. Tarski's theorem says truth for arithmetic is not definable inside arithmetic. The set of true arithmetic sentences sits at the level of the ω-jump, which is an infinite stack of ordinary halting oracles, not a fourth register. This design does not claim that set, and four Mealy machines do not decide it.

### What an extra level does buy

It buys a place to put the self-description. Level n+1 can contain the sentence "level n's row on this probe is wrong" without that sentence being a row of level n. It can contain `enc(T)` as data. It can contain the edit that proposes `T'`. That is expressiveness of the self-description: which facts have a home, and how short the description of the table can be when a meta-rule generates many rows.

It does not buy a higher computability class. A shorter description is a Kolmogorov-complexity remark relative to a chosen meta-language. Whether a meta-rule would actually shorten the tables in this language model is speculative. The complexity class of the function stays where the machines put it: regular, if every level is a finite transducer; computable, if every level is a Turing machine; unknown, if the run stops on the step budget in section 4.

## 3. The hyper-system

Three ideas share a prefix and do not share a subject.

- Hypertext is documents linked for a reader. Bush's memex (1945) and Nelson's hypertext (1965) are about that.
- A hypergraph is a vertex set plus edges that may join more than two vertices (Berge 1973). It is topology: who is connected to whom, and in what grouping.
- Hypercomputation is the computability claim in section 2.4.

A hypergraph substrate is not a hypercomputer. Choosing hyperedges for memory does not decide the halting problem. Building a reflective tower does not install hyperedges.

### Clique versus typed sparse edges

Let the symbols be a vertex set of size n. The complete undirected simple graph on those vertices has n(n−1)/2 edges. If every pair carries the same untyped link, the edge set is fixed once the vertex set is fixed. Storing it costs quadratic space and records no relational fact beyond the set of symbols. The information would have to live in the exceptions: which pairs are linked, and by what relation.

Typed sparse hyperedges are the shape that carries facts. ConceptNet 5.5 (Speer, Chin, and Havasi 2017) is a sparse graph of typed relations, not a clique. OpenCog's AtomSpace (Goertzel, Pennachin, and Geisweiller 2014; the structure is the one used in Hart and Goertzel 2008) stores atoms and links of chosen arities. This repository already stores knowledge that way. The ontology file is an interned string table plus integer triples whose relations are `IsA`, `PartOf`, `UsedFor`, and `RelatedTo`, restricted to a pruned vocabulary. That is a sparse typed edge list. Expanding it to "every symbol linked to every other" would spend quadratic space to erase the distinctions the triples exist to record.

Speculative, and labeled as such: for this language model the sparse typed graph is the better memory, and the tower in section 2 is the better process. Memory wants irregular links. Self-modeling wants ordered levels of description. They can sit side by side. Nothing in the closure theorems forces the memory to be a stack, and nothing in the graph forces the processor to be a clique.

### Does the transcriptor lift to a hypergraph?

Partly, and the regular limit comes with it.

A Mealy table is already a labeled directed graph. Vertices are states. An edge from q to q′ labeled (a, w) means "on input symbol a emit the output string w and go to q′". Composition builds a product graph. The vendored `compose` is that product, including the case where one input symbol of the inner machine emits a string that the outer machine consumes across several of its own steps.

A hyperedge of fixed finite arity can name a synchronous tuple that a binary edge would have to encode into its label: several input tapes and several output tapes read together. Elgot and Mezei (1965) treat these generalized automata and the rational relations they define. Multi-tape relations of that kind are still rational. A weight drawn from a semiring, written on the edge, is the weighted-automaton extension (Schützenberger 1961; Mohri 1997). Weights change which path wins. They do not by themselves add a stack or a tape.

What remains in force:

- A finite vertex set, finite arity, and a finite label alphabet give a finite description. Composition of those descriptions stays rational.
- An unbounded stack word hidden inside a "hyperedge" is a stack. That is the context-free tier. The vendored core exposes it only as the pushdown interface, and only as a real-time deterministic machine with one stack.
- A tape of unbounded length is the recursively enumerable tier. The registry refuses it.
- No finite hypergraph of transducer edges is an oracle machine.

So the FST fabric lifts to a hypergraph picture in the bookkeeping sense: edges become hyperedges when the relation is genuinely multi-place, and labels can carry weights. The computability stays where the memory stays. Finite memory, finite composition: regular. One stack: context-free, and only if that tier is really implemented. An oracle, infinite time, or infinite precision: hypercomputation, and none of those is a drawing of the graph.

## 4. A minimal self-modeling core

Specified, not implemented. Each stage `T_k` is a total Mealy transducer from the vendored core. An ordinary driver outside the table proposes the next table. The driver is part of the specification and is not shipped. Each `T_k` is finite-state. The driver is a bounded loop. The pair is an ordinary program with a step budget. It is not an o-machine, and it does not use the refused Chomsky tiers.

A single fixed transducer cannot grow its own state set while it is running, because Q is fixed before the run. Edits that add states are performed by the driver, which builds a new finite table and then runs that table. The object at every step remains a finite transducer.

### Encoding

`enc(T)` is `T.to_bytes()`, the canonical `TTR1` encoding: magic, version, UTF-8 state names and alphabets in UTF-8 order, start index, and the total list of rows in state-major order. The bit form is `T.to_bits()`, most-significant bit first, eight bits per byte.

The input alphabet of `T_k` is a disjoint union of three tagged sets, so a probe symbol cannot be read as a bit of the encoding:

- `probe(p)` for each symbol p of a finite probe alphabet P.
- `quote(0)`, `quote(1)`, and `quote(end)`, used to spell the bit string.
- `rewrite`, a single marker that asks for an edit script. Instruction names below are output symbols, not a second hidden channel.

The quoted encoding of T is the sequence `quote(b)` for each bit b of `T.to_bits()`, followed by `quote(end)`.

### Rewrite instructions

A rewrite script is a finite sequence of operations. The driver applies the script to a copy of `T_k`. The script is what `T_k` emits when its input is the quoted encoding followed by `rewrite`. Parsing is deterministic. If the script does not parse, or if any operation would break the Mealy invariants (exactly one row per state and input symbol, symbols drawn from the alphabets, deterministic), the driver does not repair the table. It stops with status `unknown`.

The instruction class:

| op | effect |
| --- | --- |
| `NOP` | the copy is unchanged |
| `HALT` | end the script; the copy is otherwise unchanged |
| `SET(state, input, next, output)` | overwrite one existing cell. `state`, `next`, and `input` already exist. `output` is a finite tuple of existing output symbols, possibly empty |
| `ADD_OUTPUT(symbol)` | add a symbol to the output alphabet. No new cells. Later `SET` ops may emit it |
| `ADD_STATE(name, rows)` | add a state. `rows` contains exactly one cell per current input symbol, or the op is rejected |
| `ADD_INPUT(symbol, column)` | add an input symbol. `column` contains exactly one cell per current state, or the op is rejected |

There is no `DEL`. A total function has a cell in every position; clearing a cell without a replacement is not a table. Replacing a cell is `SET`.

`T_{k+1}` is the table after the script. `T_{k+1} == T_k` means `T_{k+1}.to_bytes() == T_k.to_bytes()`. Canonical bytes, not insertion order.

### Halt

Let the probe set be a finite list of strings over P. It is chosen and recorded before the run. It is not "all of English".

- Observed behavior: `behavior(T_k)(p) = T_k.transduce(p)`.
- Self-model: `model(enc(T_k))(p)` is the output of `T_k` on the quoted encoding, then `quote(end)`, then `probe(p)`, parsed as a predicted output string under a fixed grammar (a length-prefixed list of output-symbol names). The model and the behavior are the same machine, which is the strange loop. The prediction is whatever that machine emits when it is shown its own encoding and the probe. The observation is whatever it emits on the probe alone.
- Halt when both hold: `model(enc(T_k))(p) = behavior(T_k)(p)` for every probe p, and `T_{k+1} == T_k`.

Agreement on the probe set is agreement on the probe set. It is not a theorem about the other strings. Treating probe agreement as "the model understands the language" would be speculative, and this specification does not say that.

### Existence

Kleene's second recursion theorem guarantees that for a total computable functional `f` there is an index that is a fixed point of `f`. Rogers (1967) is the same theorem for acceptable enumerations. Take `f` to be "decode a table, run this self-model, emit the next encoding". Some program is a fixed point of that `f`. The theorem does not say that the edit script, started from a particular `T_0`, finds that program. Existence of a fixed point is not convergence of this loop.

Banach's fixed-point theorem (Banach 1922) says a contraction on a nonempty complete metric space has a unique fixed point, and iteration from any start converges to it. The set of all finite tables under the discrete metric is complete, and the contractions on a discrete metric are the maps that become constant. That is too small to be interesting. On a richer metric, for example a weighted Hamming distance over the cells of one fixed state set and alphabet, a rewrite that is proved to be a contraction would converge. No such metric is established for these edit scripts. Saying the linguistic edits contract is speculative.

### Non-termination

The loop need not halt. Whether an arbitrary computable rewrite reaches a fixed point is undecidable in general. Rice's theorem (Rice 1953) says every non-trivial semantic property of partial recursive functions is undecidable. "Running this editor from this start eventually yields a table that agrees with its self-model on P" is a question about the behavior of a program. The driver does not get to answer it by inspection and then skip the run.

Two neighbouring questions are decidable, and the specification uses only those. P is finite, and each transduction is a finite walk, so the probe comparison at a given k is decidable. Byte equality of two tables is decidable. What stays undecidable is whether some later k would succeed, and whether agreement on P extends off P.

The driver therefore has a step budget B, a positive integer fixed before the run and written into the first trace record. If the halt condition has not held when k reaches B, the result is status `unknown`, together with the trace. There is no best-guess table. That is the same rule the symbolic core already uses: when no lawful answer fires, the output is `unknown`.

### Audit

Every iteration appends one record and does not rewrite earlier ones. The record holds k, `enc(T_k)`, the script, `enc(T_{k+1})`, the observed probe outputs, the predicted probe outputs, and whether the halt condition held. One JSON object per line, the discipline already used by `AppendLog` in `pslm/core/knowledge.py` and by `benchmarks/results.jsonl`. A later success does not delete the edits that preceded it. Anyone can replay the bytes.

### Prior art, and what this design does not inherit

von Neumann's self-reproducing automaton (lectures of the late 1940s, published as von Neumann 1966) separates a description, a constructor that reads the description, and a copier that copies the description into the offspring. `enc(T)` is a description. The driver is a constructor of the smallest kind: it applies a script and installs the resulting table. This design does not claim a physical constructor, a cellular space, or reproduction of anything but the table.

Ashby's homeostat (Ashby 1952) changes parameters when essential variables leave their bounds. The probe mismatch is the analogue of a variable out of bounds, and the script is the parameter change. The Law of Requisite Variety (Ashby 1956) says a regulator's variety must be at least the variety of the disturbances it is to handle. A finite table has finite variety, bounded by its cells. It is speculative to claim that agreement on a chosen probe set is requisite variety for English. The specification claims only the probe equality it checks.

von Foerster's second-order cybernetics (von Foerster 1974) studies observing systems: the observer is inside the account. Putting the transition function into the data is that move. It is a change in what the state contains. It is not a change in what a finite machine can compute.

Schmidhuber's Gödel machine (Schmidhuber 2003, 2006) rewrites its own code only after it has found a proof that the rewrite improves its expected utility. The halt condition in this document is weaker and is not that machine. Probe equality plus a stable encoding is an empirical check on a finite set. It is not a proof of optimality, and it should not be described as one.

Self-modifying code is the ordinary programmer's version of the same risk: a patch that leaves no record. The append-only trace is the constraint. The table may be replaced only by installing a new encoding and keeping the old line.

Maturana and Varela's autopoiesis (1980) is a definition of living systems: a network of processes that produces the components that sustain the network, and that distinguishes itself from its medium. A transducer that emits edits to its own table resembles that picture. The resemblance is an analogy. They were not defining Mealy machines, and this document does not claim that a fixed point of `T_k` is alive. That claim would be speculative.

## Speculative claims, collected

The following are proposals or analogies. They are not theorems of this repository and they are not implemented.

- That a meta-rule would shorten real pronunciation or ontology tables enough to matter (a Kolmogorov remark, not a measurement).
- That the edit scripts are contractions in any metric that would make Banach's theorem deliver the linguistic table we want.
- That agreement on a finite probe set is requisite variety for the language, or is evidence the model is right off the probe set.
- That a sparse hypergraph memory and a transducer tower should be combined. The suggestion fits the existing ontology shape; it is still a design choice.
- That the self-editing table is autopoietic in Maturana and Varela's sense.
- That the halt condition is a Gödel machine. It is not. It lacks the proof obligation.

What the document does claim, and is prepared to stand on: the MLP remains the logged baseline; a cybernetic core would be a new appended mode; meta-states reify the table as data; three finite-state levels do not create third-order predicates; four levels are not a hypercomputer; hypergraphs and hypercomputation are different axes; a self-model may halt on probe agreement plus a stable canonical encoding, and otherwise, within a step budget, it reports `unknown`.

## References

Ashby, W. R. (1952). *Design for a Brain*. Chapman and Hall.

Ashby, W. R. (1956). *An Introduction to Cybernetics*. Chapman and Hall.

Banach, S. (1922). Sur les opérations dans les ensembles abstraits et leur application aux équations intégrales. *Fundamenta Mathematicae*, 3, 133–181.

Berge, C. (1973). *Graphs and Hypergraphs*. North-Holland.

Blum, L., Shub, M., and Smale, S. (1989). On a theory of computation and complexity over the real numbers. *Bulletin of the American Mathematical Society*, 21(1), 1–46.

Bush, V. (1945). As we may think. *The Atlantic Monthly*, 176(1), 101–108.

Chomsky, N. (1956). Three models for the description of language. *IRE Transactions on Information Theory*, 2(3), 113–124.

Chomsky, N. (1959). On certain formal properties of grammars. *Information and Control*, 2(2), 137–167.

Copeland, B. J. (2002). Hypercomputation. *Minds and Machines*, 12, 461–502.

Elgot, C. C., and Mezei, J. E. (1965). On relations defined by generalized finite automata. *IBM Journal of Research and Development*, 9(1), 47–68.

Goertzel, B., Pennachin, C., and Geisweiller, N. (2014). *Engineering General Intelligence, Part 1*. Atlantis Press.

Hamkins, J. D., and Lewis, A. (2000). Infinite time Turing machines. *Journal of Symbolic Logic*, 65(2), 567–604.

Hart, D., and Goertzel, B. (2008). OpenCog: A software framework for integrative artificial general intelligence. In *Artificial General Intelligence 2008*. IOS Press.

Hofstadter, D. R. (1979). *Gödel, Escher, Bach: An Eternal Golden Braid*. Basic Books.

Hofstadter, D. R. (2007). *I Am a Strange Loop*. Basic Books.

Hogarth, M. (1992). Does general relativity allow an observer to view an eternity in a finite time? *Foundations of Physics Letters*, 5(2), 173–181.

Kleene, S. C. (1938). On notation for ordinal numbers. *Journal of Symbolic Logic*, 3(4), 150–155.

Maturana, H. R., and Varela, F. J. (1980). *Autopoiesis and Cognition: The Realization of the Living*. D. Reidel.

Mealy, G. H. (1955). A method for synthesizing sequential circuits. *Bell System Technical Journal*, 34(5), 1045–1079.

Mohri, M. (1997). Finite-state transducers in language and speech processing. *Computational Linguistics*, 23(2), 269–311.

Rice, H. G. (1953). Classes of recursively enumerable sets and their decision problems. *Transactions of the American Mathematical Society*, 74, 358–366.

Rogers, H. (1967). *Theory of Recursive Functions and Effective Computability*. McGraw-Hill.

Russell, B. (1908). Mathematical logic as based on the theory of types. *American Journal of Mathematics*, 30(3), 222–262.

Schmidhuber, J. (2003). Gödel machines: Self-referential universal problem solvers making provably optimal self-improvements. Technical report, IDSIA.

Schmidhuber, J. (2006). Gödel machines: Fully self-referential optimal universal self-improvers. In B. Goertzel and C. Pennachin (eds.), *Artificial General Intelligence*. Springer.

Schützenberger, M. P. (1961). On the definition of a family of automata. *Information and Control*, 4, 245–270.

Siegelmann, H. T., and Sontag, E. D. (1995). On the computational power of neural nets. *Journal of Computer and System Sciences*, 50(1), 132–150.

Smith, B. C. (1982). *Reflection and Semantics in a Procedural Language* (Technical Report MIT-LCS-TR-272). Massachusetts Institute of Technology.

Smith, B. C. (1984). Reflection and semantics in Lisp. In *Proceedings of the 11th ACM SIGACT-SIGPLAN Symposium on Principles of Programming Languages*, 23–35.

Speer, R., Chin, J., and Havasi, C. (2017). ConceptNet 5.5: An open multilingual graph of general knowledge. In *Proceedings of AAAI*.

Tarski, A. (1956). The concept of truth in formalized languages. In *Logic, Semantics, Metamathematics*. Clarendon Press. (Polish original 1933; German 1936.)

Turing, A. M. (1936). On computable numbers, with an application to the Entscheidungsproblem. *Proceedings of the London Mathematical Society*, s2-42(1), 230–265.

Turing, A. M. (1939). Systems of logic based on ordinals. *Proceedings of the London Mathematical Society*, s2-45(1), 161–228.

von Foerster, H. (ed.) (1974). *Cybernetics of Cybernetics*. Biological Computer Laboratory, University of Illinois.

von Neumann, J. (1966). *Theory of Self-Reproducing Automata*. Edited and completed by A. W. Burks. University of Illinois Press.

Wand, M., and Friedman, D. P. (1988). The mystery of the tower revealed: A non-reflective description of the reflective tower. *Lisp and Symbolic Computation*, 1(1), 11–38.

## Encoding base

Which alphabet the self-model writes in is a separate design note: [ENCODING_BASE.md](ENCODING_BASE.md). The halt condition in section 4 of this file is unchanged. That note puts a frozen byte floor under the rewritable symbol table, so a rewrite cannot consume the symbols that state the rewrite, and it uses the same fixed point: the table stops changing, and the self-model matches observed behavior on the probe set, or a budget returns `unknown` with a trace. Alphabet size is a parameter there, not a Chomsky tier. Nothing in that note is implemented.

## 2026-12-08 reservoir core

The discrete core specified above is implemented and stays runnable. Its class is `CyberneticCore`. The alias is `CyberneticV1` (the same class). Benchmark rows keep the historical label `cybernetic`. `--mode cybernetic_v1` runs that same scorer and is not a second architecture. The MLP, the tiny transformer, and this discrete core remain naive baselines. Their old rows in `benchmarks/results.jsonl` are not rewritten.

A later core does not draw that network by hand. `pslm/reservoir/` is a fixed random echo-state map. Size, density, spectral radius, and seed are the hyperparameters. The weights are generated from a deterministic integer PRNG, hashed, and never updated. Only the readout is trained, by the residual loop in `pslm.selfsup`. The combination with the symbolic core, the witness rule, and the reason this is not a designed recurrent net are in [RESERVOIR_CORE.md](RESERVOIR_CORE.md). The benchmark mode is `cybernetic_reservoir`. `Settings.reservoir_enabled` defaults to false. `pslm/core` does not import it.

## 2026-12-08 — the explicit table is historical

The principle above this heading is unchanged, and so is the program that implemented it. That program reifies the NRL table and edits priority, enable bits, and a finite guard catalog. The edits are an explicit structure: someone chose which operations exist and which guards are legal. It remains runnable as benchmark mode `cybernetic_v1` and as `Settings.cybernetic_v1_enabled`. Rows labelled `cybernetic` at or before 2026-12-08T20:43:43Z are that system. They were not relabelled.

From this date the forward cybernetic mode does not instantiate a network. A fixed random integer reservoir is generated from a seed, serialized, and never updated. Only a readout is trained, by the residual self-supervised loop. `cybernetic` is an alias of `cybernetic_reservoir`. The design of that substrate, the split between frozen weights and the trained readout, and the rule that combines the readout with the symbolic core are in [RESERVOIR_CORE.md](RESERVOIR_CORE.md).

The halt condition in section 4 is still the one the self-supervised loop uses: stop when the trained object is stable on its probe, otherwise stop at a budget with an explicit status. The reservoir does not add an oracle, and it does not turn the explicit table into a derived one. The explicit table stays as history.

PR #10's section above this one, and its `2026-12-08T23:17:53Z` benchmark rows, stay. In that block, `cybernetic` is still the explicit table. The tag `pre-merge-2026-12-08-reservoir` points at that snapshot (`678830d`) and was not moved.
