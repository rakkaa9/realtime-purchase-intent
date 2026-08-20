from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from src.build_behavior_features import IDENTIFIER_COLUMNS
from src.build_item_features import BEHAVIOR_FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS
from src.train_baseline import train_baseline
from src.train_tree_model import (
    CATEGORICAL_FEATURE_COLUMNS,
    TreeTrainingError,
    load_training_config,
    train_tree_model,
    write_report,
)


class TrainTreeModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.features = self.root / "snapshot_features.parquet"
        self.assignments = self.root / "snapshot_split_assignments.parquet"
        self.baseline_model = self.root / "baseline_logistic.joblib"
        self.stage_assignments = self.root / "snapshot_model_stage_assignments.parquet"
        self.tree_model = self.root / "lightgbm_raw.txt"
        self.calibration_predictions = self.root / "calibration_raw_predictions.parquet"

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

    def _write_inputs(self) -> None:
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
            total_rows = 1040
            base_ms = 1_600_000_000_000
            for index in range(1, total_rows + 1):
                if index <= 600:
                    split = "train"
                elif index <= 900:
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
                    elif column in (
                        "session_has_prior_addtocart",
                        "session_item_has_prior_addtocart",
                    ):
                        values.append(positive)
                    elif column == "item_available":
                        values.append(True)
                    elif column == "event_hour_utc":
                        values.append(float(index % 24))
                    elif column == "event_day_of_week_utc":
                        values.append(float(index % 7))
                    elif column in (
                        "item_category_id",
                        "item_parent_category_id",
                        "item_root_category_id",
                    ):
                        values.append(float(index % 12))
                    elif self._feature_type(column) == "BOOLEAN":
                        values.append(False)
                    else:
                        values.append(float(index % 5))
                feature_rows.append(values)
                assignment_rows.append([index, timestamp_ms, split, int(positive)])

            placeholders = ", ".join("?" for _ in feature_columns)
            connection.executemany(
                f"INSERT INTO features VALUES ({placeholders})", feature_rows
            )
            connection.execute(
                f"COPY features TO '{self.features.as_posix()}' (FORMAT PARQUET)"
            )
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
                f"COPY assignments TO '{self.assignments.as_posix()}' "
                "(FORMAT PARQUET)"
            )
        finally:
            connection.close()

    @staticmethod
    def _small_config() -> dict[str, object]:
        return {
            "max_rounds": 30,
            "early_stopping_rounds": 5,
            "log_period": 0,
            "common_parameters": {
                "objective": "binary",
                "metric": "binary_logloss",
                "learning_rate": 0.15,
                "feature_fraction": 1.0,
                "bagging_fraction": 1.0,
                "bagging_freq": 0,
                "lambda_l2": 1.0,
                "max_bin": 63,
                "feature_pre_filter": False,
                "deterministic": True,
                "force_col_wise": True,
                "verbosity": -1,
            },
            "candidates": [
                {"name": "small_7", "num_leaves": 7, "min_data_in_leaf": 10},
                {"name": "small_15", "num_leaves": 15, "min_data_in_leaf": 5},
            ],
        }

    def test_tree_training_preserves_calibration_and_test_boundaries(self) -> None:
        self._write_inputs()
        train_baseline(
            self.features,
            self.assignments,
            self.baseline_model,
            epochs=2,
            batch_size=100,
            alpha=1e-4,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )
        report = train_tree_model(
            self.features,
            self.assignments,
            self.baseline_model,
            self.stage_assignments,
            self.tree_model,
            self.calibration_predictions,
            training_config=self._small_config(),
            batch_size=100,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["all_invariants_passed"])
        self.assertFalse(report["test_policy"]["test_predictions_generated"])
        self.assertEqual(report["test_policy"]["test_rows_reserved"], 140)
        self.assertGreater(
            report["validation_subsplit"]["audit"]["purged"]["purged_rows"],
            0,
        )
        self.assertEqual(
            report["feature_policy"]["categorical_features"],
            CATEGORICAL_FEATURE_COLUMNS,
        )
        self.assertTrue(self.stage_assignments.is_file())
        self.assertTrue(self.tree_model.is_file())
        self.assertTrue(self.calibration_predictions.is_file())

        connection = duckdb.connect(database=":memory:")
        try:
            prediction_check = connection.execute(
                f"""
                SELECT
                    COUNT(*) AS rows,
                    COUNT(*) FILTER (WHERE split = 'calibration') AS calibration_rows,
                    COUNT(*) FILTER (WHERE split = 'test') AS test_rows
                FROM read_parquet('{self.calibration_predictions.as_posix()}')
                """
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(prediction_check[0], prediction_check[1])
        self.assertEqual(prediction_check[2], 0)

        json_path, markdown_path = write_report(report, self.root / "outputs")
        self.assertTrue(json_path.is_file())
        self.assertIn("状态：**PASS**", markdown_path.read_text(encoding="utf-8"))

    def test_invalid_config_is_rejected(self) -> None:
        config_path = self.root / "invalid_config.json"
        config_path.write_text(json.dumps({"max_rounds": 10}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_training_config(config_path)

    def test_missing_lightgbm_input_is_rejected(self) -> None:
        with self.assertRaises(FileNotFoundError):
            train_tree_model(
                self.root / "missing_features.parquet",
                self.root / "missing_assignments.parquet",
                self.root / "missing_baseline.joblib",
                self.stage_assignments,
                self.tree_model,
                self.calibration_predictions,
                training_config=self._small_config(),
            )


if __name__ == "__main__":
    unittest.main()
