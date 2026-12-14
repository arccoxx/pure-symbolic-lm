"""Vendored transcriptor core: alphabets, Mealy tables, composition, tiers.

The same file runs inside pure-symbolic-lm (`vendor.transcriptor`) and, if
copied unchanged, inside the upstream repository (`src/transcriptor` on
`sys.path` as the package `transcriptor`).
"""

from __future__ import annotations

import ast
import importlib
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))


def load_transcriptor():
    if (ROOT / "vendor" / "transcriptor").is_dir():
        return importlib.import_module("vendor.transcriptor")
    return importlib.import_module("transcriptor")


def package_dir() -> Path:
    if (ROOT / "vendor" / "transcriptor").is_dir():
        return ROOT / "vendor" / "transcriptor"
    return ROOT / "src" / "transcriptor"


TX = load_transcriptor()


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack(">I", len(raw)) + raw


class AlphabetTests(unittest.TestCase):
    def test_symbols_are_interned(self):
        left = TX.Symbol("alpha")
        right = TX.Symbol("alpha")
        self.assertIs(left, right)
        self.assertEqual(left.name, "alpha")
        self.assertIs(left.name, sys.intern("alpha"))

    def test_empty_name_and_non_string_are_rejected(self):
        with self.assertRaises(ValueError):
            TX.Symbol("")
        with self.assertRaises(TypeError):
            TX.Symbol(1)  # type: ignore[arg-type]

    def test_finite_alphabets_of_any_size(self):
        empty = TX.Alphabet([])
        self.assertEqual(len(empty), 0)
        one = TX.Alphabet(["only"])
        self.assertEqual(len(one), 1)
        self.assertIn("only", one)
        self.assertIn(TX.Symbol("only"), one)
        names = [f"s{i}" for i in range(100)]
        wide = TX.Alphabet(names)
        self.assertEqual(len(wide), 100)
        self.assertEqual([sym.name for sym in wide.symbols], names)

    def test_duplicate_symbol_is_rejected(self):
        with self.assertRaises(ValueError):
            TX.Alphabet(["a", "b", "a"])

    def test_interned_symbol_is_shared_across_alphabets(self):
        first = TX.Alphabet(["x"])
        second = TX.Alphabet(["y", "x"])
        self.assertIs(first.symbols[0], second.symbols[1])

    def test_declaration_order_is_kept_and_canonical_order_is_utf8(self):
        alphabet = TX.Alphabet(["b", "a", "é"])
        self.assertEqual([sym.name for sym in alphabet.symbols], ["b", "a", "é"])
        canonical = [sym.name for sym in alphabet.sorted_symbols()]
        self.assertEqual(canonical, sorted(["b", "a", "é"], key=lambda name: name.encode("utf-8")))


class TableTests(unittest.TestCase):
    def _machine(self, order: str = "forward"):
        rows = [
            ("q1", "b", "q0", ("y", "y")),
            ("q0", "a", "q1", "x"),
            ("q0", "b", "q0", ""),
            ("q1", "a", "q1", ()),
        ]
        if order == "reverse":
            rows = list(reversed(rows))
        return TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["b", "a"]),
            output_alphabet=TX.Alphabet(["y", "x"]),
            start="q0",
            transitions=rows,
        )

    def test_transduce_emits_output_strings(self):
        machine = self._machine()
        self.assertEqual(machine.transduce(["a", "b"]), ("x", "y", "y"))
        self.assertEqual(machine.transduce(["b"]), ())
        self.assertEqual(machine.transduce([]), ())

    def test_character_string_is_a_sequence_of_symbols(self):
        machine = self._machine()
        self.assertEqual(machine.transduce("ab"), machine.transduce(["a", "b"]))

    def test_multi_character_alphabet_rejects_a_bare_string(self):
        machine = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["aa", "b"]),
            output_alphabet=TX.Alphabet(["z"]),
            start="s",
            transitions=[("s", "aa", "s", "z"), ("s", "b", "s", "z")],
        )
        with self.assertRaises(TypeError):
            machine.transduce("aab")

    def test_disagreement_abstains_instead_of_picking_a_row(self):
        machine = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["a"]),
            output_alphabet=TX.Alphabet(["x", "y"]),
            start="q0",
            transitions=[
                ("q0", "a", "q0", "x"),
                ("q0", "a", "q0", "y"),
            ],
        )
        report = machine.run(["a"])
        self.assertEqual(report.output, "unknown")
        self.assertEqual(report.trace[-1]["id"], "conflict")
        self.assertNotIn(report.output, {("x",), ("y",)})
        with self.assertRaises(ValueError):
            machine.to_bytes()
        agreed = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["a"]),
            output_alphabet=TX.Alphabet(["x"]),
            start="q0",
            transitions=[("q0", "a", "q0", "x"), ("q0", "a", "q0", "x")],
        )
        self.assertEqual(agreed.transduce(["a"]), ("x",))

    def test_missing_transition_is_unknown(self):
        machine = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["a", "b"]),
            output_alphabet=TX.Alphabet(["x"]),
            start="q0",
            transitions=[("q0", "a", "q0", "x")],
        )
        report = machine.run(["b"])
        self.assertEqual(report.output, "unknown")
        self.assertEqual(report.trace[-1]["id"], "no-transition")
        self.assertEqual(machine.transduce(["a"]), ("x",))

    def test_symbol_outside_the_alphabet_is_unknown(self):
        machine = self._machine()
        report = machine.run(["a", "nope"])
        self.assertEqual(report.output, "unknown")
        self.assertEqual(report.trace[-1]["id"], "symbol-outside-alphabet")
        self.assertNotEqual(report.output, ("x",))

    def test_canonical_bytes_ignore_insertion_order(self):
        forward = self._machine("forward")
        reverse = self._machine("reverse")
        self.assertEqual(forward.to_bytes(), reverse.to_bytes())

    def test_byte_and_bit_round_trip(self):
        machine = self._machine()
        raw = machine.to_bytes()
        self.assertTrue(raw.startswith(b"TTR1"))
        restored = TX.MealyTransducer.from_bytes(raw)
        self.assertEqual(restored.to_bytes(), raw)
        self.assertEqual(restored.transduce(["a", "b", "a"]), machine.transduce(["a", "b", "a"]))
        bits = machine.to_bits()
        self.assertEqual(len(bits), len(raw) * 8)
        self.assertEqual(bits[:8], f"{raw[0]:08b}")
        self.assertEqual(bits[0], "1" if raw[0] & 0x80 else "0")
        self.assertEqual(TX.MealyTransducer.from_bits(bits).to_bytes(), raw)
        with self.assertRaises(ValueError):
            TX.MealyTransducer.from_bits(bits + "2")
        with self.assertRaises(ValueError):
            TX.MealyTransducer.from_bits(bits[:-1])

    def test_golden_ttr1_layout(self):
        machine = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["a"]),
            output_alphabet=TX.Alphabet(["b"]),
            start="q0",
            transitions=[("q0", "a", "q0", "b")],
        )
        # TTR1, version u16=1, then big-endian counts and UTF-8 strings.
        # One transition: state 0, input 0, next 0, one output symbol at index 0.
        expected = b"".join(
            [
                b"TTR1",
                struct.pack(">H", 1),
                struct.pack(">I", 1),
                struct.pack(">I", 0),
                struct.pack(">I", 1),
                _pack_str("q0"),
                struct.pack(">I", 0),
                struct.pack(">I", 1),
                _pack_str("a"),
                struct.pack(">I", 1),
                _pack_str("b"),
                struct.pack(">I", 0),
                struct.pack(">I", 1),
                struct.pack(">I", 0),
                struct.pack(">I", 0),
                struct.pack(">I", 0),
                struct.pack(">I", 1),
                struct.pack(">I", 0),
            ]
        )
        self.assertEqual(machine.to_bytes(), expected)
        with self.assertRaises(ValueError):
            TX.MealyTransducer.from_bytes(b"XXXX" + expected[4:])
        with self.assertRaises(ValueError):
            TX.MealyTransducer.from_bytes(expected + b"\x00")
        with self.assertRaises(ValueError):
            TX.MealyTransducer.from_bytes(expected[:-1])

    def test_multi_character_symbol_is_one_symbol(self):
        machine = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["aa", "b"]),
            output_alphabet=TX.Alphabet(["aa", "z"]),
            start="s",
            transitions=[
                ("s", "aa", "s", "aa"),
                ("s", "b", "s", ("z", "z")),
            ],
        )
        self.assertEqual(machine.transduce(["aa", "b"]), ("aa", "z", "z"))
        self.assertEqual(TX.MealyTransducer.from_bytes(machine.to_bytes()).transduce(["aa"]), ("aa",))


class CompositionTests(unittest.TestCase):
    def test_composed_output_equals_sequential_application(self):
        inner = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["a", "b"]),
            output_alphabet=TX.Alphabet(["x", "y"]),
            start="p|q",
            transitions=[
                ("p|q", "a", "p", ("x", "y")),
                ("p|q", "b", "p", ""),
                ("p", "a", "p|q", "x"),
                ("p", "b", "p", ("y",)),
            ],
        )
        outer = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["x", "y"]),
            output_alphabet=TX.Alphabet(["z", "w"]),
            start="q|r",
            transitions=[
                ("q|r", "x", "r", "z"),
                ("q|r", "y", "q|r", ("w", "w")),
                ("r", "x", "q|r", ""),
                ("r", "y", "r", "z"),
            ],
        )
        composed = TX.compose(outer, inner)
        self.assertIsInstance(composed, TX.MealyTransducer)
        probes = [
            [],
            ["a"],
            ["b"],
            ["a", "b"],
            ["b", "a"],
            ["a", "a", "b"],
            ["b", "b", "a", "b"],
        ]
        for probe in probes:
            sequential = outer.transduce(list(inner.transduce(probe)))
            self.assertEqual(composed.transduce(probe), sequential, probe)
        self.assertEqual(composed.to_bytes(), TX.MealyTransducer.from_bytes(composed.to_bytes()).to_bytes())
        self.assertNotEqual(TX.pair_state("A|B", "C"), TX.pair_state("A", "B|C"))

    def test_empty_inner_output_leaves_outer_in_place(self):
        inner = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["a", "b"]),
            output_alphabet=TX.Alphabet(["x"]),
            start="s",
            transitions=[("s", "a", "s", ""), ("s", "b", "s", "x")],
        )
        outer = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["x"]),
            output_alphabet=TX.Alphabet(["y"]),
            start="t",
            transitions=[("t", "x", "t", "y")],
        )
        composed = TX.compose(outer, inner)
        self.assertEqual(composed.transduce(["a"]), ())
        self.assertEqual(composed.transduce(["a", "b"]), outer.transduce(list(inner.transduce(["a", "b"]))))

    def test_alphabet_mismatch_is_rejected(self):
        inner = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["a"]),
            output_alphabet=TX.Alphabet(["x"]),
            start="s",
            transitions=[("s", "a", "s", "x")],
        )
        outer = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["y"]),
            output_alphabet=TX.Alphabet(["z"]),
            start="t",
            transitions=[("t", "y", "t", "z")],
        )
        with self.assertRaises(ValueError):
            TX.compose(outer, inner)


class StackTests(unittest.TestCase):
    def test_stack_unit(self):
        stack = TX.Stack()
        self.assertIsNone(stack.peek())
        self.assertEqual(len(stack), 0)
        stack.push("X")
        stack.push("Y")
        self.assertEqual(stack.peek(), "Y")
        self.assertEqual(stack.pop(), "Y")
        self.assertEqual(stack.pop(), "X")
        with self.assertRaises(IndexError):
            stack.pop()
        with self.assertRaises(ValueError):
            stack.push("")

    def test_pushdown_transduces_an_bn(self):
        machine = TX.PushdownTransducer(
            input_alphabet=TX.Alphabet(["a", "b"]),
            output_alphabet=TX.Alphabet(["c"]),
            stack_alphabet=TX.Alphabet(["X"]),
            start="q0",
            transitions=[
                ("q0", "a", None, "q0", ("push", "X"), ""),
                ("q0", "a", "X", "q0", ("push", "X"), ""),
                ("q0", "b", "X", "q1", ("pop",), "c"),
                ("q1", "b", "X", "q1", ("pop",), "c"),
            ],
        )
        self.assertIn("context-free", (machine.__class__.__doc__ or "").lower())
        self.assertIn("stack", (machine.__class__.__doc__ or "").lower())
        self.assertEqual(machine.transduce(["a", "a", "b", "b"]), ("c", "c"))
        self.assertEqual(machine.transduce(["a", "b"]), ("c",))
        self.assertEqual(machine.transduce([]), ())
        self.assertEqual(machine.transduce(["a", "b", "b"]), "unknown")
        self.assertEqual(machine.run(["a", "b", "b"]).trace[-1]["id"], "no-transition")

    def test_pushdown_disagreement_abstains(self):
        machine = TX.PushdownTransducer(
            input_alphabet=TX.Alphabet(["a"]),
            output_alphabet=TX.Alphabet(["c"]),
            stack_alphabet=TX.Alphabet(["X"]),
            start="q0",
            transitions=[
                ("q0", "a", None, "q0", ("push", "X"), "c"),
                ("q0", "a", None, "q0", ("noop",), ""),
            ],
        )
        report = machine.run(["a"])
        self.assertEqual(report.output, "unknown")
        self.assertEqual(report.trace[-1]["id"], "conflict")


class TierTests(unittest.TestCase):
    def test_registry_lists_four_chomsky_tiers(self):
        self.assertEqual(
            {tier.value for tier in TX.TIER_REGISTRY},
            {"regular", "context-free", "context-sensitive", "recursively-enumerable"},
        )
        self.assertEqual(TX.TIER_REGISTRY[TX.Tier.REGULAR]["chomsky_type"], 3)
        self.assertEqual(TX.TIER_REGISTRY[TX.Tier.CONTEXT_FREE]["chomsky_type"], 2)
        self.assertEqual(TX.TIER_REGISTRY[TX.Tier.CONTEXT_SENSITIVE]["chomsky_type"], 1)
        self.assertEqual(TX.TIER_REGISTRY[TX.Tier.RECURSIVELY_ENUMERABLE]["chomsky_type"], 0)
        self.assertEqual(TX.TIER_REGISTRY[TX.Tier.REGULAR]["status"], "implemented")
        self.assertEqual(TX.TIER_REGISTRY[TX.Tier.CONTEXT_FREE]["status"], "interface")
        self.assertEqual(TX.TIER_REGISTRY[TX.Tier.CONTEXT_SENSITIVE]["status"], "refused")
        self.assertEqual(TX.TIER_REGISTRY[TX.Tier.RECURSIVELY_ENUMERABLE]["status"], "refused")

    def test_regular_tier_builds_a_transducer(self):
        machine = TX.instantiate(
            TX.Tier.REGULAR,
            input_alphabet=TX.Alphabet(["a"]),
            output_alphabet=TX.Alphabet(["b"]),
            start="q0",
            transitions=[("q0", "a", "q0", "b")],
        )
        self.assertEqual(machine.transduce(["a", "a"]), ("b", "b"))

    def test_context_free_tier_builds_the_pushdown_interface(self):
        machine = TX.instantiate(
            TX.Tier.CONTEXT_FREE,
            input_alphabet=TX.Alphabet(["a"]),
            output_alphabet=TX.Alphabet(["c"]),
            stack_alphabet=TX.Alphabet(["X"]),
            start="q0",
            transitions=[("q0", "a", None, "q0", ("push", "X"), "c")],
        )
        self.assertIsInstance(machine, TX.PushdownTransducer)
        self.assertEqual(machine.transduce(["a"]), ("c",))

    def test_context_sensitive_tier_is_refused(self):
        with self.assertRaises(NotImplementedError) as caught:
            TX.instantiate(TX.Tier.CONTEXT_SENSITIVE)
        message = str(caught.exception).lower()
        self.assertIn("context-sensitive", message)
        self.assertIn("not implemented", message)

    def test_recursively_enumerable_tier_is_refused(self):
        with self.assertRaises(NotImplementedError) as caught:
            TX.instantiate(TX.Tier.RECURSIVELY_ENUMERABLE)
        message = str(caught.exception).lower()
        self.assertIn("recursively-enumerable", message)
        self.assertIn("not implemented", message)

    def test_unknown_tier_is_rejected(self):
        with self.assertRaises(TypeError):
            TX.instantiate("regular")  # type: ignore[arg-type]

    def test_diophantine_name_is_the_refused_enumerable_tier(self):
        self.assertIs(TX.DIOPHANTINE, TX.Tier.RECURSIVELY_ENUMERABLE)
        with self.assertRaises(NotImplementedError) as caught:
            TX.instantiate(TX.DIOPHANTINE)
        message = str(caught.exception).lower()
        self.assertIn("diophantine", message)
        self.assertIn("not implemented", message)

    def test_pushdown_composition_is_not_invented(self):
        with self.assertRaises(NotImplementedError) as caught:
            TX.compose_pushdown()
        self.assertIn("composition", str(caught.exception).lower())


class AcceptanceTests(unittest.TestCase):
    def test_caesar_direct_map_and_wrap(self):
        plus3 = TX.caesar(3)
        plus1 = TX.caesar(1)
        minus2 = TX.caesar(-2)
        self.assertEqual(plus3.transduce("HELLO"), tuple("KHOOR"))
        self.assertEqual(minus2.transduce("KHOOR"), tuple("IFMMP"))
        self.assertEqual(plus1.transduce("HELLO"), tuple("IFMMP"))
        self.assertEqual(TX.compose(minus2, plus3).transduce("HELLO"), plus1.transduce("HELLO"))
        self.assertEqual(plus3.transduce("Y"), ("B",))
        self.assertEqual(minus2.transduce("B"), ("Z",))
        self.assertEqual(plus1.transduce("Y"), ("Z",))
        self.assertEqual(TX.compose(plus1, plus3.inverse()).transduce("HELLO"), minus2.transduce("HELLO"))
        self.assertEqual(minus2.inverse().transduce("IFMMP"), tuple("KHOOR"))
        refused = minus2.run("KHOOR!")
        self.assertEqual(refused.output, "unknown")
        self.assertEqual(refused.trace[-1]["id"], "symbol-outside-alphabet")
        self.assertEqual(set(refused.trace[0]), {"id", "input", "map", "next", "offset", "output", "state"})
        self.assertEqual(refused.trace[0]["output"], ("I",))
        self.assertEqual(refused.trace[0]["offset"], 0)
        self.assertEqual(refused.trace[-1]["offset"], 5)
        self.assertTrue(refused.trace[0]["id"].startswith("t"))
        self.assertEqual(plus1.level, "regular")

    def test_hex_shift(self):
        self.assertEqual(TX.hex_shift(1).transduce("4B"), tuple("5C"))

    def test_parity_and_all_fold(self):
        self.assertEqual(TX.parity().transduce("110"), ("1", "0", "0"))
        empty = TX.all_bits().run("")
        self.assertEqual(empty.output, ())
        self.assertEqual(empty.final_state, "1")
        self.assertEqual(TX.all_bits().run("111").final_state, "1")
        self.assertEqual(TX.all_bits().run("110").final_state, "0")
        self.assertEqual(TX.nested_brackets().level, "context-free")

    def test_bounded_caesar_polynomial_matches_the_table(self):
        for shift in (-2, 1, 3):
            pairs = TX.bounded_caesar_pairs(shift)
            self.assertEqual(len(pairs), 26)
            machine = TX.caesar(shift)
            for x, y in pairs:
                letter = chr(ord("A") + x)
                self.assertEqual(machine.transduce(letter), (chr(ord("A") + y),))
        with self.assertRaises(ValueError):
            TX.bounded_caesar_pairs(26)

    def test_brackets_past_a_fixed_depth_are_refused(self):
        regular = TX.depth_bounded_brackets(1)
        stacked = TX.nested_brackets()
        self.assertEqual(regular.transduce("()"), ("x",))
        self.assertEqual(regular.transduce("(())"), "unknown")
        self.assertEqual(regular.run("(())").trace[-1]["id"], "no-transition")
        self.assertEqual(stacked.transduce("(())"), ("x", "x"))
        self.assertEqual(stacked.transduce("((()))"), ("x", "x", "x"))

    def test_erasing_map_has_no_invented_inverse(self):
        machine = TX.MealyTransducer(
            input_alphabet=TX.Alphabet(["a"]),
            output_alphabet=TX.Alphabet(["x"]),
            start="q0",
            transitions=[("q0", "a", "q0", "")],
        )
        with self.assertRaises(ValueError) as caught:
            machine.inverse()
        self.assertIn("no inverse", str(caught.exception).lower())


class IsolationTests(unittest.TestCase):
    def test_vendor_sources_are_stdlib_only(self):
        allowed_roots = set(sys.stdlib_module_names) | {"vendor", "transcriptor"}
        for path in package_dir().rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    modules = [node.module or ""]
                else:
                    continue
                for name in modules:
                    root_name = name.split(".")[0]
                    self.assertNotIn(root_name, {"numpy", "torch", "np"})
                    self.assertIn(root_name, allowed_roots, f"{path.name} imports {name}")

    def test_optional_import_leaves_the_symbolic_core_bit_identical(self):
        core_dir = ROOT / "pslm" / "core"
        self.assertTrue(core_dir.is_dir(), "pslm/core is part of this repository; the isolation check does not skip")
        for path in core_dir.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("transcriptor", text)
            self.assertNotIn("vendor", text)
        from pslm.core.engine import Engine
        from pslm.core.trace import canonical

        engine = Engine(ROOT / "data" / "stack")
        before = canonical(engine.answer("spelling-to-sound", "cat"))
        importlib.import_module("vendor.transcriptor")
        after = canonical(engine.answer("spelling-to-sound", "cat"))
        self.assertEqual(before, after)
        missing = engine.answer("phrasebook", "this phrase is not in the book")
        self.assertEqual(missing["output"], "unknown")
        self.assertEqual(missing["status"], "unknown")


if __name__ == "__main__":
    unittest.main()
