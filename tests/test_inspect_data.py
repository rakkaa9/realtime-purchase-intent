from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.inspect_data import (
    DataValidationError,
    _find_cycles,
    build_profile,
    write_profile,
)


class InspectDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.raw_dir = self.root / "data" / "raw"
        self.raw_dir.mkdir(parents=True)
        base = 1_440_000_000_000

        self._write_csv(
            "events.csv",
            ["timestamp", "visitorid", "event", "itemid", "transactionid"],
            [
                [base, 1, "view", 10, ""],
                [base + 300_000, 1, "addtocart", 10, ""],
                [base + 600_000, 1, "transaction", 10, 900],
                [base + 1_800_001, 1, "view", 11, ""],
                [base, 2, "view", 20, ""],
                [base, 2, "addtocart", 20, ""],
            ],
        )
        self._write_csv(
            "item_properties_part1.csv",
            ["timestamp", "itemid", "property", "value"],
            [
                [base - 1_000, 10, "categoryid", 2],
                [base - 1_000, 10, "available", 1],
                [base - 1_000, 11, "categoryid", 2],
            ],
        )
        self._write_csv(
            "item_properties_part2.csv",
            ["timestamp", "itemid", "property", "value"],
            [
                [base - 1_000, 11, "available", 1],
                [base - 1_000, 20, "categoryid", 2],
                [base - 1_000, 20, "available", 1],
            ],
        )
        self._write_csv(
            "category_tree.csv",
            ["categoryid", "parentid"],
            [[1, ""], [2, 1]],
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_csv(self, name: str, header: list[str], rows: list[list[object]]) -> None:
        with (self.raw_dir / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    def test_build_profile_and_write_reports(self) -> None:
        profile = build_profile(
            self.raw_dir,
            memory_limit="512MB",
            threads=1,
            top_n=5,
            temp_dir=self.root / "duckdb_temp",
        )

        self.assertEqual(profile["overall_status"], "PASS")
        self.assertEqual(profile["events"]["summary"]["row_count"], 6)
        self.assertEqual(profile["events"]["summary"]["unique_visitors"], 2)
        self.assertEqual(profile["events"]["time_gap_analysis"]["sessions_15m"], 3)
        self.assertEqual(profile["events"]["time_gap_analysis"]["sessions_30m"], 2)
        self.assertEqual(profile["item_properties"]["summary"]["row_count"], 6)
        self.assertEqual(
            profile["item_properties"]["event_item_coverage"]["event_items_with_category"],
            3,
        )
        self.assertEqual(profile["category_tree"]["unique_categories"], 2)

        json_path, markdown_path = write_profile(profile, self.root / "outputs")
        self.assertTrue(json_path.is_file())
        self.assertTrue(markdown_path.is_file())
        self.assertIn("总体状态：**PASS**", markdown_path.read_text(encoding="utf-8"))

    def test_header_mismatch_is_rejected(self) -> None:
        self._write_csv("events.csv", ["wrong"], [[1]])
        with self.assertRaises(DataValidationError):
            build_profile(self.raw_dir, memory_limit="512MB", threads=1)

    def test_missing_file_is_rejected(self) -> None:
        (self.raw_dir / "category_tree.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            build_profile(self.raw_dir, memory_limit="512MB", threads=1)

    def test_invalid_memory_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_profile(self.raw_dir, memory_limit="four GB", threads=1)

    def test_cycle_detection(self) -> None:
        self.assertEqual(_find_cycles({1: 2, 2: 3, 3: 1, 4: 4}), [[1, 2, 3], [4]])


if __name__ == "__main__":
    unittest.main()
