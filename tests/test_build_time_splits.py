from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from src.build_behavior_features import IDENTIFIER_COLUMNS
from src.build_item_features import BEHAVIOR_FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS
from src.build_time_splits import (
    ASSIGNMENT_COLUMNS,
    TimeSplitBuildError,
    build_time_splits,
    write_report,
)


class BuildTimeSplitsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.features = self.root / "snapshot_features.parquet"
        self.labels = self.root / "snapshots_labeled.parquet"
        self.output = self.root / "snapshot_split_assignments.parquet"
        self.base_ms = 1_600_000_000_000
        self.validation_start_ms = self.base_ms + 30 * 60 * 1000
        self.test_start_ms = self.base_ms + 60 * 60 * 1000

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    @staticmethod
    def _feature_type(column: str) -> str:
        identifier_types = {
            "snapshot_id": "BIGINT",
            "source_event_id": "BIGINT",
            "timestamp_ms": "BIGINT",
            "event_time_utc": "TIMESTAMPTZ",
            "visitorid": "BIGINT",
            "itemid": "BIGINT",
            "session_number": "BIGINT",
            "session_id": "VARCHAR",
        }
        if column in identifier_types:
            return identifier_types[column]
        if (
            column.startswith("is_")
            or column.startswith("current_event_is_")
            or "has_prior" in column
            or column == "user_item_was_purchased_before"
        ):
            return "BOOLEAN"
        return "DOUBLE"

    def _write_inputs(self, *, mismatch_item: bool = False) -> None:
        feature_columns = (
            IDENTIFIER_COLUMNS + BEHAVIOR_FEATURE_COLUMNS + ITEM_FEATURE_COLUMNS
        )
        connection = duckdb.connect(database=":memory:")
        try:
            definitions = ", ".join(
                f'"{column}" {self._feature_type(column)}'
                for column in feature_columns
            )
            connection.execute(f"CREATE TABLE features ({definitions})")

            offsets_minutes = [0, 5, 20, 30, 40, 50, 60, 70, 80]
            targets = [False, True, True, False, True, False, False, True, None]
            feature_rows: list[list[object]] = []
            label_rows: list[list[object]] = []
            for index, (offset, target) in enumerate(
                zip(offsets_minutes, targets, strict=True), start=1
            ):
                timestamp_ms = self.base_ms + offset * 60 * 1000
                event_time = datetime.fromtimestamp(timestamp_ms / 1000, tz=UTC)
                identifiers: dict[str, object] = {
                    "snapshot_id": index,
                    "source_event_id": index * 10,
                    "timestamp_ms": timestamp_ms,
                    "event_time_utc": event_time,
                    "visitorid": index,
                    "itemid": 100 + index,
                    "session_number": 1,
                    "session_id": f"{index}:1",
                }
                row: list[object] = []
                for column in feature_columns:
                    if column in identifiers:
                        row.append(identifiers[column])
                    elif self._feature_type(column) == "BOOLEAN":
                        row.append(False)
                    else:
                        row.append(0.0)
                feature_rows.append(row)
                label_rows.append(
                    [
                        index,
                        index * 10,
                        timestamp_ms,
                        index,
                        (100 + index + 1) if mismatch_item and index == 1 else 100 + index,
                        1,
                        f"{index}:1",
                        target is not None,
                        target,
                    ]
                )

            placeholders = ", ".join("?" for _ in feature_columns)
            connection.executemany(
                f"INSERT INTO features VALUES ({placeholders})", feature_rows
            )
            connection.execute(
                f"COPY features TO '{self.features.as_posix()}' (FORMAT PARQUET)"
            )
            connection.execute(
                """
                CREATE TABLE labels (
                    snapshot_id BIGINT,
                    source_event_id BIGINT,
                    timestamp_ms BIGINT,
                    visitorid BIGINT,
                    itemid BIGINT,
                    session_number BIGINT,
                    session_id VARCHAR,
                    is_observed_15m BOOLEAN,
                    label_purchase_15m BOOLEAN
                )
                """
            )
            connection.executemany(
                "INSERT INTO labels VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", label_rows
            )
            connection.execute(
                f"COPY labels TO '{self.labels.as_posix()}' (FORMAT PARQUET)"
            )
        finally:
            connection.close()

    def test_explicit_boundaries_purge_crossing_label_windows(self) -> None:
        self._write_inputs()
        report = build_time_splits(
            self.features,
            self.labels,
            self.output,
            validation_start_ms=self.validation_start_ms,
            test_start_ms=self.test_start_ms,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["audit"]["all_invariants_passed"])
        self.assertEqual(
            report["audit"]["assignment_summary"]["modeling_rows"], 6
        )
        self.assertEqual(
            report["audit"]["excluded_rows"]["purged_train_validation_rows"], 1
        )
        self.assertEqual(
            report["audit"]["excluded_rows"]["purged_validation_test_rows"], 1
        )
        self.assertEqual(
            report["audit"]["excluded_rows"]["right_censored_rows"], 1
        )

        connection = duckdb.connect(database=":memory:")
        try:
            columns = [
                row[0]
                for row in connection.execute(
                    "DESCRIBE SELECT * FROM read_parquet(?)", [str(self.output)]
                ).fetchall()
            ]
            split_counts = dict(
                connection.execute(
                    """
                    SELECT split, COUNT(*)
                    FROM read_parquet(?)
                    GROUP BY split
                    """,
                    [str(self.output)],
                ).fetchall()
            )
        finally:
            connection.close()
        self.assertEqual(columns, ASSIGNMENT_COLUMNS)
        self.assertEqual(split_counts, {"train": 2, "validation": 2, "test": 2})

        json_path, markdown_path = write_report(report, self.root / "outputs")
        self.assertTrue(json_path.is_file())
        self.assertIn("状态：**PASS**", markdown_path.read_text(encoding="utf-8"))

    def test_identifier_mismatch_is_rejected(self) -> None:
        self._write_inputs(mismatch_item=True)
        with self.assertRaises(TimeSplitBuildError):
            build_time_splits(
                self.features,
                self.labels,
                self.output,
                validation_start_ms=self.validation_start_ms,
                test_start_ms=self.test_start_ms,
                memory_limit="512MB",
                threads=1,
            )

    def test_existing_output_requires_explicit_overwrite(self) -> None:
        self._write_inputs()
        build_time_splits(
            self.features,
            self.labels,
            self.output,
            validation_start_ms=self.validation_start_ms,
            test_start_ms=self.test_start_ms,
            memory_limit="512MB",
            threads=1,
        )
        with self.assertRaises(FileExistsError):
            build_time_splits(
                self.features,
                self.labels,
                self.output,
                validation_start_ms=self.validation_start_ms,
                test_start_ms=self.test_start_ms,
                memory_limit="512MB",
                threads=1,
            )


if __name__ == "__main__":
    unittest.main()
