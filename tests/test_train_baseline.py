from __future__ import annotations

import tempfile
import unittest
import warnings
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import joblib
import numpy as np

from src.build_behavior_features import IDENTIFIER_COLUMNS
from src.build_item_features import BEHAVIOR_FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS
from src.train_baseline import (
    TRANSFORMED_FEATURE_NAMES,
    BaselineTrainingError,
    evaluate_probabilities,
    train_baseline,
    write_report,
)


class TrainBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.features = self.root / "snapshot_features.parquet"
        self.assignments = self.root / "snapshot_split_assignments.parquet"
        self.model = self.root / "baseline_logistic.joblib"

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

    def _write_inputs(self, *, assignment_schema_error: bool = False) -> None:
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
            feature_rows: list[list[object]] = []
            assignment_rows: list[list[object]] = []
            total_rows = 640
            base_ms = 1_600_000_000_000
            for index in range(1, total_rows + 1):
                if index <= 400:
                    split = "train"
                elif index <= 560:
                    split = "validation"
                else:
                    split = "test"
                positive = index % 10 == 0
                timestamp_ms = base_ms + index * 60_000
                identifiers: dict[str, object] = {
                    "snapshot_id": index,
                    "source_event_id": index * 10,
                    "timestamp_ms": timestamp_ms,
                    "event_time_utc": datetime.fromtimestamp(
                        timestamp_ms / 1000, tz=UTC
                    ),
                    "visitorid": index,
                    "itemid": 100 + index % 20,
                    "session_number": 1,
                    "session_id": f"{index}:1",
                }
                values: list[object] = []
                for column in feature_columns:
                    if column in identifiers:
                        values.append(identifiers[column])
                    elif column == "current_event_is_addtocart":
                        values.append(positive)
                    elif column == "session_has_prior_addtocart":
                        values.append(positive)
                    elif column == "item_available":
                        values.append(True)
                    elif column == "event_hour_utc":
                        values.append(float(index % 24))
                    elif column == "event_day_of_week_utc":
                        values.append(float(index % 7))
                    elif self._feature_type(column) == "BOOLEAN":
                        values.append(False)
                    else:
                        values.append(float(index % 5))
                feature_rows.append(values)
                assignment_rows.append(
                    [index, timestamp_ms, split, int(positive)]
                )

            placeholders = ", ".join("?" for _ in feature_columns)
            connection.executemany(
                f"INSERT INTO features VALUES ({placeholders})", feature_rows
            )
            connection.execute(
                f"COPY features TO '{self.features.as_posix()}' (FORMAT PARQUET)"
            )
            if assignment_schema_error:
                connection.execute(
                    """
                    CREATE TABLE assignments (
                        snapshot_id BIGINT,
                        split VARCHAR,
                        target_purchase_15m UTINYINT
                    )
                    """
                )
                connection.executemany(
                    "INSERT INTO assignments VALUES (?, ?, ?)",
                    [[row[0], row[2], row[3]] for row in assignment_rows],
                )
            else:
                connection.execute(
                    """
                    CREATE TABLE assignments (
                        snapshot_id BIGINT,
                        timestamp_ms BIGINT,
                        split VARCHAR,
                        target_purchase_15m UTINYINT
                    )
                    """
                )
                connection.executemany(
                    "INSERT INTO assignments VALUES (?, ?, ?, ?)", assignment_rows
                )
            connection.execute(
                f"COPY assignments TO '{self.assignments.as_posix()}' (FORMAT PARQUET)"
            )
        finally:
            connection.close()

    def test_train_and_validation_baselines(self) -> None:
        self._write_inputs()
        report = train_baseline(
            self.features,
            self.assignments,
            self.model,
            epochs=2,
            batch_size=100,
            alpha=1e-4,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["all_invariants_passed"])
        self.assertFalse(report["test_policy"]["test_predictions_generated"])
        self.assertEqual(report["test_policy"]["test_rows_reserved"], 80)
        self.assertGreater(
            report["validation_results"]["incremental_logistic"][
                "average_precision"
            ],
            report["validation_results"]["constant_train_prevalence"][
                "average_precision"
            ],
        )
        self.assertTrue(self.model.is_file())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            bundle = joblib.load(self.model)
        self.assertEqual(
            bundle["transformed_feature_names"], TRANSFORMED_FEATURE_NAMES
        )

        json_path, markdown_path = write_report(report, self.root / "outputs")
        self.assertTrue(json_path.is_file())
        self.assertIn("状态：**PASS**", markdown_path.read_text(encoding="utf-8"))

    def test_assignment_schema_mismatch_is_rejected(self) -> None:
        self._write_inputs(assignment_schema_error=True)
        with self.assertRaises(BaselineTrainingError):
            train_baseline(
                self.features,
                self.assignments,
                self.model,
                epochs=1,
                batch_size=100,
                memory_limit="512MB",
                threads=1,
            )

    def test_constant_probability_ties_are_not_artificially_split(self) -> None:
        target = np.array([0, 0, 0, 1] * 25, dtype=np.uint8)
        probability = np.full(len(target), 0.20, dtype=np.float64)
        metrics = evaluate_probabilities(target, probability)

        self.assertEqual(len(metrics["calibration_bins"]), 1)
        self.assertAlmostEqual(
            metrics["expected_calibration_error_10_equal_frequency_bins"],
            0.05,
        )
        self.assertEqual(metrics["top_fraction_metrics"]["top_1pct"]["lift"], 1.0)
        self.assertIsNone(
            metrics["top_fraction_metrics"]["top_1pct"]["selected_positives"]
        )

    def test_existing_model_requires_explicit_overwrite(self) -> None:
        self._write_inputs()
        train_baseline(
            self.features,
            self.assignments,
            self.model,
            epochs=1,
            batch_size=100,
            memory_limit="512MB",
            threads=1,
        )
        with self.assertRaises(FileExistsError):
            train_baseline(
                self.features,
                self.assignments,
                self.model,
                epochs=1,
                batch_size=100,
                memory_limit="512MB",
                threads=1,
            )


if __name__ == "__main__":
    unittest.main()
