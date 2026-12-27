import unittest
from itertools import combinations

from countdown.puzzles import Puzzle, grade, make_splits


class TestGrade(unittest.TestCase):
    puzzle = Puzzle((2, 3, 7), 23, "(3*7)+2")

    def test_accepts_other_solutions_and_operator_precedence(self):
        for response in ("  7 * 3 + 2\n", "2+3*7", "(2+(7*3))"):
            with self.subTest(response=response):
                self.assertEqual(grade(self.puzzle, response), "correct")
        self.assertEqual(grade(self.puzzle, "(2+3)*7"), "wrong")
        self.assertEqual(grade(Puzzle((3, 4, 6), 5, "6-(4-3)"), "(3-4)+6"), "correct")

    def test_exact_multiset_even_if_result_matches(self):
        for response in ("23", "7*3+2+0", "21+2", "7*3+2+7-7"):
            with self.subTest(response=response):
                self.assertEqual(grade(self.puzzle, response), "numbers")
        repeated = Puzzle((2, 2, 3), 7, "2+2+3")
        self.assertEqual(grade(repeated, "3+2+2"), "correct")
        self.assertEqual(grade(repeated, "2*2+3"), "correct")
        self.assertEqual(grade(repeated, "2*3+3"), "numbers")

    def test_rejects_unsupported_syntax_and_oversized_inputs(self):
        invalid = (
            "",
            " ",
            "I think 7*3+2",
            "7*3+2=23",
            "7*3+2 # yes",
            "7*3+2\n23",
            "7*3+2;",
            "7*3+2\x00",
            "(7*3+2",
            "2(3+7)",
            "7 3 2",
            "7***3+2",
            "7*3--2",
            "+7*3+2",
            "7**3+2",
            "7**(9**999999)",
            "7/3+2",
            "7//3+2",
            "7*3+02",
            "7*3+2.0",
            "7*3+2e0",
            "７*3+2",
            "7*3+0x2",
            "7*3+2_0",
            "abs(7*3+2)",
            "__import__('sys')",
            "(" * 5000 + "7*3+2" + ")" * 5000,
            "9" * 5000,
        )
        for response in invalid:
            with self.subTest(response=response[:40]):
                self.assertEqual(grade(self.puzzle, response), "format")


class TestSplits(unittest.TestCase):
    def test_defaults_are_solvable_unique_and_disjoint(self):
        splits = make_splits()
        sizes = {name: len(rows) for name, rows in splits.items()}
        self.assertEqual(sizes, {"train": 1500, "val": 64, "test": 100, "hard": 100})
        groups = {}
        for name, puzzles in splits.items():
            groups[name] = set()
            seen = set()
            for p in puzzles:
                self.assertEqual(len(p.numbers), 4 if name == "hard" else 3)
                self.assertTrue(all(1 <= x <= 20 for x in p.numbers))
                self.assertNotIn(p.target, p.numbers)
                self.assertGreater(p.target, 0)
                self.assertEqual(grade(p, p.solution), "correct", p)
                group = tuple(sorted(p.numbers))
                self.assertNotIn((group, p.target), seen)
                seen.add((group, p.target))
                groups[name].add(group)
            for op in "+-*":
                self.assertTrue(any(op in p.solution for p in puzzles))
        for a, b in combinations(splits, 2):
            self.assertTrue(groups[a].isdisjoint(groups[b]), (a, b))

    def test_reproducibility_and_stable_holdouts(self):
        a = make_splits(7, 12, 5, 6, 7)
        self.assertEqual(a, make_splits(7, 12, 5, 6, 7))
        self.assertNotEqual(a, make_splits(8, 12, 5, 6, 7))
        b = make_splits(7, 25, 5, 6, 7)
        for split in ("val", "test", "hard"):
            self.assertEqual(a[split], b[split])
        self.assertEqual(a["train"], b["train"][:12])

    def test_empty_and_out_of_range_sizes(self):
        self.assertTrue(all(not s for s in make_splits(1, 0, 0, 0, 0).values()))
        with self.assertRaises(ValueError):
            make_splits(train_size=-1)
        with self.assertRaises(ValueError):
            make_splits(train_size=0, val_size=100_000)
