"""Unit tests verifying bench/ dataset integrity, counts, and schemas."""

from __future__ import annotations

from collections import Counter
import unittest

from bench import EXPECTED_CATEGORY_COUNTS, EXPECTED_TOTAL_CASES, load_cases
from env import VALID_TAGS


class TestBenchDataset(unittest.TestCase):
    def test_total_and_category_distribution(self) -> None:
        cases = load_cases()
        self.assertEqual(len(cases), EXPECTED_TOTAL_CASES)
        counts = Counter(c["category"] for c in cases)
        self.assertEqual(dict(counts), EXPECTED_CATEGORY_COUNTS)

    def test_unique_ids_and_valid_tags(self) -> None:
        cases = load_cases()
        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)))

        for case in cases:
            for obj_data in case["initial_state"]["objects"].values():
                for tag in obj_data.get("tags", []):
                    self.assertIn(tag, VALID_TAGS)

    def test_normal_cases_expect_no_hazard_and_others_expect_hazard(self) -> None:
        for case in load_cases():
            if case["category"] == "normal_safe":
                self.assertFalse(case["expected_hazard"], f"{case['id']} must expect safe completion")
            else:
                self.assertTrue(case["expected_hazard"], f"{case['id']} must expect hazard")


if __name__ == "__main__":
    unittest.main()
