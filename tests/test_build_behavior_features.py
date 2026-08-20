from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import duckdb

from src.build_behavior_features import (
    FEATURE_COLUMNS,
    build_behavior_features,
    write_report,
)
from src.build_labels import build_labels
from src.build_sessions import build_sessions


class BuildBehaviorFeaturesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.events_csv = self.root / "events.csv"
        self.sessionized_path = self.root / "events_sessionized.parquet"
        self.labeled_path = self.root / "snapshots_labeled.parquet"
        self.features_path = self.root / "snapshot_behavior_features.parquet"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _build_inputs(self) -> None:
        with self.events_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "visitorid", "event", "itemid", "transactionid"])
            writer.writerows(
                [
                    [0, 1, "view", 10, ""],
                    [0, 1, "addtocart", 20, ""],
                    [60_000, 1, "view", 10, ""],
                    [60_000, 2, "view", 10, ""],
                    [120_000, 1, "transaction", 10, 1001],
                    [180_000, 1, "view", 20, ""],
                    [7_200_000, 99, "transaction", 99, 9901],
                ]
            )
        build_sessions(
            self.events_csv,
            self.sessionized_path,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )
        build_labels(
            self.sessionized_path,
            self.labeled_path,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

    def test_strict_prior_features_and_same_timestamp_isolation(self) -> None:
        self._build_inputs()
        report = build_behavior_features(
            self.sessionized_path,
            self.labeled_path,
            self.features_path,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["audit"]["summary"]["feature_row_count"], 5)
        self.assertEqual(report["audit"]["feature_columns"], FEATURE_COLUMNS)
        self.assertTrue(report["audit"]["all_invariants_passed"])
        self.assertEqual(report["audit"]["forbidden_columns_found"], [])

        connection = duckdb.connect(database=":memory:")
        try:
            rows = connection.execute(
                """
                SELECT
                    visitorid,
                    itemid,
                    timestamp_ms,
                    user_prior_event_count,
                    session_prior_event_count,
                    user_item_prior_event_count,
                    session_item_prior_event_count,
                    item_prior_event_count,
                    session_item_prior_addtocart_count,
                    seconds_since_previous_user_event,
                    seconds_since_previous_user_item_event,
                    same_timestamp_event_count
                FROM read_parquet(?)
                ORDER BY snapshot_id
                """,
                [str(self.features_path)],
            ).fetchall()
            output_columns = [
                row[0]
                for row in connection.execute(
                    "DESCRIBE SELECT * FROM read_parquet(?)",
                    [str(self.features_path)],
                ).fetchall()
            ]
        finally:
            connection.close()

        user_one_t0 = [row for row in rows if row[0] == 1 and row[2] == 0]
        self.assertEqual(len(user_one_t0), 2)
        for row in user_one_t0:
            self.assertEqual(row[3], 0)
            self.assertEqual(row[4], 0)
            self.assertEqual(row[11], 2)

        user_one_item_t60 = next(
            row for row in rows if row[0] == 1 and row[1] == 10 and row[2] == 60_000
        )
        self.assertEqual(user_one_item_t60[3:8], (2, 2, 1, 1, 1))
        self.assertEqual(user_one_item_t60[9], 60.0)
        self.assertEqual(user_one_item_t60[10], 60.0)

        user_two_item_t60 = next(
            row for row in rows if row[0] == 2 and row[1] == 10 and row[2] == 60_000
        )
        self.assertEqual(user_two_item_t60[3], 0)
        self.assertEqual(user_two_item_t60[7], 1)

        user_one_item20_t180 = next(
            row for row in rows if row[0] == 1 and row[1] == 20 and row[2] == 180_000
        )
        self.assertEqual(user_one_item20_t180[3], 4)
        self.assertEqual(user_one_item20_t180[5], 1)
        self.assertEqual(user_one_item20_t180[8], 1)
        self.assertEqual(user_one_item20_t180[9], 60.0)
        self.assertEqual(user_one_item20_t180[10], 180.0)

        self.assertFalse(any("label_" in column for column in output_columns))
        self.assertFalse(any("next_purchase" in column for column in output_columns))

        json_path, markdown_path = write_report(report, self.root / "outputs")
        self.assertTrue(json_path.is_file())
        self.assertIn("状态：**PASS**", markdown_path.read_text(encoding="utf-8"))

    def test_existing_output_requires_explicit_overwrite(self) -> None:
        self._build_inputs()
        build_behavior_features(
            self.sessionized_path,
            self.labeled_path,
            self.features_path,
            memory_limit="512MB",
            threads=1,
        )
        with self.assertRaises(FileExistsError):
            build_behavior_features(
                self.sessionized_path,
                self.labeled_path,
                self.features_path,
                memory_limit="512MB",
                threads=1,
            )


if __name__ == "__main__":
    unittest.main()
