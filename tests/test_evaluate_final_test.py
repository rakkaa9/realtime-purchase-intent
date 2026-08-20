from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import joblib
import numpy as np

from src.evaluate_final_test import (
    MAX_AP_RELATIVE_DROP,
    FinalTestError,
    _quality_alerts,
    evaluate_final_test,
)
from src.train_tree_model import EXPECTED_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS


class _FakeBooster:
    def __init__(self, *, model_file: str) -> None:
        self.model_file = model_file

    def feature_name(self) -> list[str]:
        return RAW_FEATURE_COLUMNS

    def predict(self, features: np.ndarray, *, num_iteration: int) -> np.ndarray:
        del num_iteration
        score = np.nan_to_num(features[:, 0], nan=0.0)
        return np.where(score > 0, 0.70, 0.05).astype(np.float64)


class EvaluateFinalTestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.features = self.root / "features.parquet"
        self.assignments = self.root / "stages.parquet"
        self.model = self.root / "model.txt"
        self.calibrator = self.root / "calibrator.joblib"
        self.module8 = self.root / "module8.json"
        self.module9 = self.root / "module9.json"
        self.output = self.root / "test_predictions.parquet"
        self.model.write_text("frozen synthetic model", encoding="utf-8")
        self._write_inputs()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_inputs(self) -> None:
        rows = 200
        connection = duckdb.connect(database=":memory:")
        try:
            definitions = []
            identifier_types = {
                "snapshot_id": "BIGINT",
                "source_event_id": "BIGINT",
                "timestamp_ms": "BIGINT",
                "event_time_utc": "TIMESTAMP",
                "visitorid": "BIGINT",
                "itemid": "BIGINT",
                "session_number": "BIGINT",
                "session_id": "VARCHAR",
            }
            for column in EXPECTED_FEATURE_COLUMNS:
                definitions.append(f"{column} {identifier_types.get(column, 'DOUBLE')}")
            connection.execute(f"CREATE TABLE features ({', '.join(definitions)})")
            feature_rows = []
            for index in range(rows):
                target = 1 if index % 10 == 0 else 0
                values: list[object] = [
                    index + 1,
                    index + 10_000,
                    1_600_000_000_000 + index * 60_000,
                    "2020-09-13 00:00:00",
                    index // 2,
                    index % 20,
                    1,
                    f"session-{index // 5}",
                ]
                feature_values = {name: 0.0 for name in RAW_FEATURE_COLUMNS}
                feature_values["current_event_is_addtocart"] = float(target)
                feature_values["user_item_prior_trigger_count"] = float(index % 2)
                feature_values["user_prior_trigger_count"] = float(index % 3)
                feature_values["item_prior_event_count"] = float(index % 4)
                feature_values["is_category_missing"] = float(index % 5 == 0)
                feature_values["is_availability_missing"] = float(index % 6 == 0)
                values.extend(feature_values[name] for name in RAW_FEATURE_COLUMNS)
                feature_rows.append(tuple(values))
            placeholders = ", ".join("?" for _ in EXPECTED_FEATURE_COLUMNS)
            connection.executemany(
                f"INSERT INTO features VALUES ({placeholders})", feature_rows
            )
            connection.execute(
                "CREATE TABLE stages (snapshot_id BIGINT, timestamp_ms BIGINT, split VARCHAR, target_purchase_15m UTINYINT)"
            )
            stage_rows = [
                (index + 1, 1_600_000_000_000 + index * 60_000, "test", 1 if index % 10 == 0 else 0)
                for index in range(rows)
            ]
            connection.executemany("INSERT INTO stages VALUES (?, ?, ?, ?)", stage_rows)
            connection.execute(f"COPY features TO '{self.features.as_posix()}' (FORMAT PARQUET)")
            connection.execute(f"COPY stages TO '{self.assignments.as_posix()}' (FORMAT PARQUET)")
        finally:
            connection.close()

        model_hash = hashlib.sha256(self.model.read_bytes()).hexdigest()
        module8 = {
            "status": "PASS",
            "all_invariants_passed": True,
            "selection": {
                "candidate_accepted_as_final_raw_model": True,
                "selected_candidate": "synthetic",
                "selected_best_iteration": 12,
            },
            "test_policy": {"test_predictions_generated": False, "test_rows_reserved": rows},
            "calibration_period_raw_results": {"roc_auc": 0.95, "average_precision": 0.70},
        }
        module9 = {
            "status": "PASS",
            "all_invariants_passed": True,
            "selection": {"selected_method": "identity"},
            "test_policy": {"test_predictions_generated": False},
        }
        bundle = {
            "selected_method": "identity",
            "estimator": None,
            "probability_clip_epsilon": 1e-12,
            "base_tree_model_sha256": model_hash,
            "base_tree_candidate": "synthetic",
            "base_tree_best_iteration": 12,
        }
        self.module8.write_text(json.dumps(module8), encoding="utf-8")
        self.module9.write_text(json.dumps(module9), encoding="utf-8")
        joblib.dump(bundle, self.calibrator)

    def _run(self) -> dict[str, object]:
        with patch("src.evaluate_final_test.lightgbm.Booster", _FakeBooster):
            return evaluate_final_test(
                self.features,
                self.assignments,
                self.model,
                self.calibrator,
                self.module8,
                self.module9,
                self.output,
                batch_size=100,
                min_segment_positives=1,
                min_segment_negatives=1,
                time_slices=2,
                memory_limit="512MB",
                threads=1,
                temp_dir=self.root / "duckdb_temp",
            )

    def test_complete_final_evaluation_writes_one_prediction_per_test_row(self) -> None:
        report = self._run()
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["settings"]["selected_calibration_method"], "identity")
        self.assertEqual(report["prediction_output_checks"]["rows"], 200)
        self.assertTrue(report["test_policy"]["future_tuning_on_test_forbidden"])
        self.assertTrue(self.output.is_file())

    def test_existing_prediction_output_requires_explicit_overwrite(self) -> None:
        self.output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            self._run()

    def test_model_hash_mismatch_is_rejected_before_scoring(self) -> None:
        self.model.write_text("changed model", encoding="utf-8")
        with self.assertRaises(FinalTestError):
            self._run()

    def test_quality_alert_threshold_is_fixed(self) -> None:
        test = {"roc_auc": 0.90, "average_precision": 0.79, "log_loss": 0.04,
                "expected_calibration_error_10_equal_frequency_bins": 0.001}
        constant = {"log_loss": 0.06}
        reference = {"roc_auc": 0.91, "average_precision": 1.0}
        result = _quality_alerts(test, constant, reference)
        self.assertTrue(MAX_AP_RELATIVE_DROP == 0.20)
        self.assertTrue(result["alerts"]["average_precision_relative_drop_exceeds_20pct"])


if __name__ == "__main__":
    unittest.main()
