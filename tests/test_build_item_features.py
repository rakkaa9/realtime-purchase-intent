from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import duckdb

from src.build_behavior_features import build_behavior_features
from src.build_item_features import (
    ITEM_FEATURE_COLUMNS,
    ItemFeatureBuildError,
    build_item_features,
    write_report,
)
from src.build_labels import build_labels
from src.build_sessions import build_sessions


class BuildItemFeaturesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.events_csv = self.root / "events.csv"
        self.sessionized = self.root / "events_sessionized.parquet"
        self.labels = self.root / "snapshots_labeled.parquet"
        self.behavior = self.root / "snapshot_behavior_features.parquet"
        self.property1 = self.root / "item_properties_part1.csv"
        self.property2 = self.root / "item_properties_part2.csv"
        self.category_tree = self.root / "category_tree.csv"
        self.output = self.root / "snapshot_features.parquet"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    @staticmethod
    def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    def _build_inputs(
        self,
        *,
        invalid_availability: bool = False,
        unmapped_category: bool = False,
    ) -> None:
        self._write_csv(
            self.events_csv,
            ["timestamp", "visitorid", "event", "itemid", "transactionid"],
            [
                [50, 1, "view", 10, ""],
                [50, 2, "view", 20, ""],
                [100, 1, "addtocart", 10, ""],
                [200, 1, "view", 10, ""],
                [7_200_000, 99, "transaction", 99, 9901],
            ],
        )
        self._write_csv(
            self.property1,
            ["timestamp", "itemid", "property", "value"],
            [
                [0, 10, "categoryid", 2],
                [0, 10, "available", 1],
                [100, 10, "categoryid", 3],
                [
                    0 if unmapped_category else 100,
                    20,
                    "categoryid",
                    999 if unmapped_category else 2,
                ],
            ],
        )
        self._write_csv(
            self.property2,
            ["timestamp", "itemid", "property", "value"],
            [
                [150, 10, "available", 2 if invalid_availability else 0],
                [100, 20, "available", 1],
            ],
        )
        self._write_csv(
            self.category_tree,
            ["categoryid", "parentid"],
            [[1, ""], [2, 1], [3, 1]],
        )

        build_sessions(
            self.events_csv,
            self.sessionized,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )
        build_labels(
            self.sessionized,
            self.labels,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )
        build_behavior_features(
            self.sessionized,
            self.labels,
            self.behavior,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

    def test_asof_boundaries_missingness_and_category_hierarchy(self) -> None:
        self._build_inputs()
        report = build_item_features(
            self.behavior,
            [self.property1, self.property2],
            self.category_tree,
            self.output,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["audit"]["summary"]["feature_rows"], 4)
        self.assertEqual(report["audit"]["item_feature_columns"], ITEM_FEATURE_COLUMNS)
        self.assertTrue(report["audit"]["all_invariants_passed"])

        connection = duckdb.connect(database=":memory:")
        try:
            rows = connection.execute(
                """
                SELECT
                    visitorid,
                    itemid,
                    timestamp_ms,
                    item_category_id,
                    item_parent_category_id,
                    item_root_category_id,
                    item_category_depth,
                    item_available,
                    is_category_missing,
                    is_category_hierarchy_missing,
                    is_availability_missing,
                    category_age_days,
                    availability_age_days
                FROM read_parquet(?)
                ORDER BY snapshot_id
                """,
                [str(self.output)],
            ).fetchall()
        finally:
            connection.close()

        item10_t50 = next(row for row in rows if row[1] == 10 and row[2] == 50)
        self.assertEqual(item10_t50[3:8], (2, 1, 1, 1, 1))
        self.assertFalse(item10_t50[8])
        self.assertFalse(item10_t50[9])
        self.assertFalse(item10_t50[10])

        item10_t100 = next(row for row in rows if row[1] == 10 and row[2] == 100)
        self.assertEqual(item10_t100[3], 3)
        self.assertEqual(item10_t100[7], 1)
        self.assertEqual(item10_t100[11], 0.0)

        item10_t200 = next(row for row in rows if row[1] == 10 and row[2] == 200)
        self.assertEqual(item10_t200[3], 3)
        self.assertEqual(item10_t200[7], 0)
        self.assertGreater(item10_t200[11], 0)
        self.assertGreater(item10_t200[12], 0)

        item20_t50 = next(row for row in rows if row[1] == 20)
        self.assertIsNone(item20_t50[3])
        self.assertIsNone(item20_t50[7])
        self.assertTrue(item20_t50[8])
        self.assertFalse(item20_t50[9])
        self.assertTrue(item20_t50[10])

        json_path, markdown_path = write_report(report, self.root / "outputs")
        self.assertTrue(json_path.is_file())
        self.assertIn("状态：**PASS**", markdown_path.read_text(encoding="utf-8"))

    def test_category_value_missing_from_tree_is_flagged_not_rejected(self) -> None:
        self._build_inputs(unmapped_category=True)
        report = build_item_features(
            self.behavior,
            [self.property1, self.property2],
            self.category_tree,
            self.output,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

        self.assertEqual(report["status"], "PASS")
        self.assertEqual(
            report["property_audit"]["hierarchy_checks"][
                "category_records_without_tree_node"
            ],
            1,
        )
        connection = duckdb.connect(database=":memory:")
        try:
            row = connection.execute(
                """
                SELECT
                    item_category_id,
                    item_parent_category_id,
                    item_root_category_id,
                    item_category_depth,
                    is_category_missing,
                    is_category_hierarchy_missing
                FROM read_parquet(?)
                WHERE itemid = 20
                """,
                [str(self.output)],
            ).fetchone()
        finally:
            connection.close()

        self.assertEqual(row[0], 999)
        self.assertEqual(row[1:4], (None, None, None))
        self.assertFalse(row[4])
        self.assertTrue(row[5])

    def test_invalid_availability_is_rejected(self) -> None:
        self._build_inputs(invalid_availability=True)
        with self.assertRaises(ItemFeatureBuildError):
            build_item_features(
                self.behavior,
                [self.property1, self.property2],
                self.category_tree,
                self.output,
                memory_limit="512MB",
                threads=1,
            )


if __name__ == "__main__":
    unittest.main()
