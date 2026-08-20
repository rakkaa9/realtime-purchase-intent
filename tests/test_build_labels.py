from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import duckdb

from src.build_labels import LabelBuildError, build_labels, write_report
from src.build_sessions import build_sessions


class BuildLabelsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.events_csv = self.root / "events.csv"
        self.sessionized_path = self.root / "events_sessionized.parquet"
        self.labeled_path = self.root / "snapshots_labeled.parquet"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_events(self, rows: list[list[object]]) -> None:
        with self.events_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "visitorid", "event", "itemid", "transactionid"])
            writer.writerows(rows)

    def _build_module2_fixture(self) -> None:
        self._write_events(
            [
                # The purchase at t=0 is excluded; the next purchase at 5m labels the view.
                [0, 1, "view", 10, ""],
                [0, 1, "transaction", 10, 101],
                [300_000, 1, "transaction", 10, 102],
                # Exactly 15m is positive for the 15m label.
                [0, 2, "view", 20, ""],
                [900_000, 2, "transaction", 20, 201],
                # One millisecond beyond 15m is negative at 15m and positive at 30m.
                [0, 3, "view", 30, ""],
                [900_001, 3, "transaction", 30, 301],
                # No later purchase produces observed negative labels.
                [0, 4, "view", 40, ""],
                # Exactly 5m of remaining data is observed for 5m only.
                [6_900_000, 5, "view", 50, ""],
                # Exactly 1h and 2h boundaries.
                [3_600_000, 6, "view", 60, ""],
                [7_200_000, 6, "transaction", 60, 601],
                [0, 7, "view", 70, ""],
                [7_200_000, 7, "transaction", 70, 701],
                # One millisecond short of a complete 5m observation is censored.
                [6_900_001, 8, "view", 80, ""],
                # Establish the global observation endpoint without adding a trigger.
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

    def test_label_boundaries_and_right_censoring(self) -> None:
        self._build_module2_fixture()
        report = build_labels(
            self.sessionized_path,
            self.labeled_path,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["audit"]["summary"]["snapshot_count"], 8)
        self.assertTrue(report["audit"]["all_invariants_passed"])

        connection = duckdb.connect(database=":memory:")
        try:
            rows = connection.execute(
                """
                SELECT
                    visitorid,
                    next_purchase_timestamp_ms,
                    is_observed_5m,
                    label_purchase_5m,
                    is_observed_15m,
                    label_purchase_15m,
                    label_purchase_30m,
                    label_purchase_1h,
                    label_purchase_2h
                FROM read_parquet(?)
                ORDER BY visitorid
                """,
                [str(self.labeled_path)],
            ).fetchall()
        finally:
            connection.close()
        by_visitor = {row[0]: row for row in rows}

        self.assertEqual(by_visitor[1][1], 300_000)
        self.assertTrue(by_visitor[1][3])
        self.assertFalse(by_visitor[2][3])
        self.assertTrue(by_visitor[2][5])
        self.assertFalse(by_visitor[3][5])
        self.assertTrue(by_visitor[3][6])
        self.assertFalse(by_visitor[4][3])
        self.assertTrue(by_visitor[5][2])
        self.assertFalse(by_visitor[5][3])
        self.assertFalse(by_visitor[5][4])
        self.assertIsNone(by_visitor[5][5])
        self.assertTrue(by_visitor[6][7])
        self.assertTrue(by_visitor[7][8])
        self.assertFalse(by_visitor[8][2])
        self.assertIsNone(by_visitor[8][3])

        json_path, markdown_path = write_report(report, self.root / "outputs")
        self.assertTrue(json_path.is_file())
        self.assertIn("状态：**PASS**", markdown_path.read_text(encoding="utf-8"))

    def test_existing_output_requires_explicit_overwrite(self) -> None:
        self._build_module2_fixture()
        build_labels(
            self.sessionized_path,
            self.labeled_path,
            memory_limit="512MB",
            threads=1,
        )
        with self.assertRaises(FileExistsError):
            build_labels(
                self.sessionized_path,
                self.labeled_path,
                memory_limit="512MB",
                threads=1,
            )

    def test_missing_module2_column_is_rejected(self) -> None:
        connection = duckdb.connect(database=":memory:")
        try:
            connection.execute(
                "COPY (SELECT 1::BIGINT AS event_id) TO "
                f"'{self.sessionized_path.as_posix()}' (FORMAT PARQUET)"
            )
        finally:
            connection.close()
        with self.assertRaises(LabelBuildError):
            build_labels(
                self.sessionized_path,
                self.labeled_path,
                memory_limit="512MB",
                threads=1,
            )


if __name__ == "__main__":
    unittest.main()
