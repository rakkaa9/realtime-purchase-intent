from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import duckdb

from src.build_sessions import SessionBuildError, build_sessions, write_report


class BuildSessionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.events_path = self.root / "events.csv"
        self.output_path = self.root / "events_sessionized.parquet"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_events(self, rows: list[list[object]]) -> None:
        with self.events_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "visitorid", "event", "itemid", "transactionid"])
            writer.writerows(rows)

    def test_deduplication_session_boundary_and_purchase_eligibility(self) -> None:
        self._write_events(
            [
                [900_001, 1, "transaction", 10, 500],
                [0, 1, "view", 10, ""],
                [0, 1, "view", 10, ""],
                [900_000, 1, "addtocart", 10, ""],
                [1_000_000, 1, "view", 20, ""],
                [1_800_001, 1, "view", 10, ""],
                [2_700_002, 1, "view", 10, ""],
                [0, 2, "addtocart", 30, ""],
                [0, 2, "view", 30, ""],
                [0, 3, "transaction", 40, 600],
                [0, 3, "view", 40, ""],
                [1, 3, "view", 40, ""],
            ]
        )

        report = build_sessions(
            self.events_path,
            self.output_path,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

        summary = report["audit"]["summary"]
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(summary["raw_row_count"], 12)
        self.assertEqual(summary["cleaned_row_count"], 11)
        self.assertEqual(summary["removed_exact_duplicates"], 1)
        self.assertEqual(summary["session_count"], 4)
        self.assertEqual(summary["trigger_event_count"], 9)
        self.assertEqual(summary["eligible_prediction_event_count"], 7)
        self.assertEqual(summary["excluded_after_purchase_count"], 2)
        self.assertTrue(report["audit"]["all_invariants_passed"])
        self.assertEqual(report["audit"]["output_checks"]["parquet_row_count"], 11)
        self.assertEqual(report["audit"]["output_checks"]["unique_event_ids"], 11)

        connection = duckdb.connect(database=":memory:")
        try:
            rows = connection.execute(
                """
                SELECT
                    visitorid,
                    timestamp_ms,
                    event,
                    itemid,
                    session_number,
                    same_timestamp_event_count,
                    is_prediction_eligible
                FROM read_parquet(?)
                ORDER BY event_id
                """,
                [str(self.output_path)],
            ).fetchall()
        finally:
            connection.close()

        visitor_one = [row for row in rows if row[0] == 1]
        self.assertEqual([row[4] for row in visitor_one], [1, 1, 1, 1, 1, 2])

        same_time_visitor_two = [row for row in rows if row[0] == 2]
        self.assertEqual([row[5] for row in same_time_visitor_two], [2, 2])

        visitor_three_views = [
            row for row in rows if row[0] == 3 and row[2] == "view"
        ]
        self.assertTrue(visitor_three_views[0][6])
        self.assertFalse(visitor_three_views[1][6])

        json_path, markdown_path = write_report(report, self.root / "outputs")
        self.assertTrue(json_path.is_file())
        self.assertIn("状态：**PASS**", markdown_path.read_text(encoding="utf-8"))

    def test_existing_output_requires_explicit_overwrite(self) -> None:
        self._write_events([[0, 1, "view", 10, ""]])
        build_sessions(
            self.events_path,
            self.output_path,
            memory_limit="512MB",
            threads=1,
        )
        with self.assertRaises(FileExistsError):
            build_sessions(
                self.events_path,
                self.output_path,
                memory_limit="512MB",
                threads=1,
            )

    def test_invalid_event_type_is_rejected(self) -> None:
        self._write_events([[0, 1, "wishlist", 10, ""]])
        with self.assertRaises(SessionBuildError):
            build_sessions(
                self.events_path,
                self.output_path,
                memory_limit="512MB",
                threads=1,
            )

    def test_invalid_session_gap_is_rejected(self) -> None:
        self._write_events([[0, 1, "view", 10, ""]])
        with self.assertRaises(ValueError):
            build_sessions(
                self.events_path,
                self.output_path,
                session_gap_minutes=0,
                memory_limit="512MB",
                threads=1,
            )


if __name__ == "__main__":
    unittest.main()
