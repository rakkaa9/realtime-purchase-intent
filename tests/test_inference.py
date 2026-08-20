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

from src.inference import InferenceError, PurchaseIntentModel
from src.score_snapshots import BatchScoringError, score_snapshots
from src.train_tree_model import EXPECTED_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS


class _FakeBooster:
    def __init__(self, *, model_file: str) -> None:
        self.model_file = model_file

    def feature_name(self) -> list[str]:
        return RAW_FEATURE_COLUMNS

    def predict(self, features: np.ndarray, *, num_iteration: int) -> np.ndarray:
        if num_iteration != 12:
            raise AssertionError("Frozen best iteration was not used.")
        first_feature = np.nan_to_num(features[:, 0], nan=0.0)
        return np.where(first_feature > 0, 0.60, 0.02).astype(np.float64)


class InferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.model_path = self.root / "lightgbm.txt"
        self.calibrator_path = self.root / "calibrator.joblib"
        self.module8_report_path = self.root / "module8.json"
        self.input_path = self.root / "features.parquet"
        self.output_path = self.root / "probabilities.parquet"
        self.model_path.write_text("synthetic frozen model", encoding="utf-8")
        self._write_artifacts()
        self._write_features()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_artifacts(self) -> None:
        model_hash = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        report = {
            "status": "PASS",
            "all_invariants_passed": True,
            "selection": {
                "candidate_accepted_as_final_raw_model": True,
                "selected_candidate": "synthetic_31_leaves",
                "selected_best_iteration": 12,
            },
            "feature_policy": {"feature_columns": RAW_FEATURE_COLUMNS},
        }
        bundle = {
            "selected_method": "identity",
            "estimator": None,
            "probability_clip_epsilon": 1e-12,
            "base_tree_model_sha256": model_hash,
            "base_tree_candidate": "synthetic_31_leaves",
            "base_tree_best_iteration": 12,
        }
        self.module8_report_path.write_text(json.dumps(report), encoding="utf-8")
        joblib.dump(bundle, self.calibrator_path)

    def _write_features(self, *, invalid_schema: bool = False) -> None:
        connection = duckdb.connect(database=":memory:")
        try:
            columns = EXPECTED_FEATURE_COLUMNS[:-1] if invalid_schema else EXPECTED_FEATURE_COLUMNS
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
            definitions = [
                f"{column} {identifier_types.get(column, 'DOUBLE')}" for column in columns
            ]
            connection.execute(f"CREATE TABLE features ({', '.join(definitions)})")
            rows = []
            for index in range(200):
                values: dict[str, object] = {
                    "snapshot_id": index + 1,
                    "source_event_id": index + 10_000,
                    "timestamp_ms": 1_600_000_000_000 + index * 60_000,
                    "event_time_utc": "2020-09-13 00:00:00",
                    "visitorid": index // 2,
                    "itemid": index % 20,
                    "session_number": 1,
                    "session_id": f"session-{index // 5}",
                }
                values.update({name: 0.0 for name in RAW_FEATURE_COLUMNS})
                values["current_event_is_addtocart"] = float(index % 2)
                rows.append(tuple(values[column] for column in columns))
            placeholders = ", ".join("?" for _ in columns)
            connection.executemany(f"INSERT INTO features VALUES ({placeholders})", rows)
            connection.execute(
                f"COPY features TO '{self.input_path.as_posix()}' (FORMAT PARQUET)"
            )
        finally:
            connection.close()

    def _load(self) -> PurchaseIntentModel:
        with patch("src.inference.lightgbm.Booster", _FakeBooster):
            return PurchaseIntentModel.load(
                self.model_path,
                self.calibrator_path,
                self.module8_report_path,
            )

    def test_load_and_predict_matrix_use_frozen_iteration_and_identity(self) -> None:
        model = self._load()
        matrix = np.zeros((2, len(RAW_FEATURE_COLUMNS)), dtype=np.float32)
        matrix[1, 0] = 1.0
        probabilities = model.predict_matrix(matrix, RAW_FEATURE_COLUMNS)
        np.testing.assert_allclose(probabilities, np.array([0.02, 0.60]))
        self.assertEqual(model.metadata.best_iteration, 12)
        self.assertEqual(model.metadata.calibration_method, "identity")

    def test_wrong_feature_order_is_rejected(self) -> None:
        model = self._load()
        matrix = np.zeros((1, len(RAW_FEATURE_COLUMNS)), dtype=np.float32)
        wrong_order = list(reversed(RAW_FEATURE_COLUMNS))
        with self.assertRaises(InferenceError):
            model.predict_matrix(matrix, wrong_order)

    def test_missing_record_feature_is_rejected(self) -> None:
        model = self._load()
        record = {name: 0.0 for name in RAW_FEATURE_COLUMNS[:-1]}
        with self.assertRaises(InferenceError):
            model.predict_records([record])

    def test_model_hash_mismatch_is_rejected(self) -> None:
        self.model_path.write_text("changed model", encoding="utf-8")
        with self.assertRaises(InferenceError):
            self._load()

    def test_batch_scoring_writes_requested_rows_without_labels(self) -> None:
        with patch("src.inference.lightgbm.Booster", _FakeBooster):
            report = score_snapshots(
                self.input_path,
                self.output_path,
                self.model_path,
                self.calibrator_path,
                self.module8_report_path,
                batch_size=100,
                limit=120,
                memory_limit="512MB",
                threads=1,
                temp_dir=self.root / "duckdb_temp",
            )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["output_checks"]["rows"], 120)
        self.assertTrue(report["invariants"]["no_labels_loaded"])
        self.assertTrue(self.output_path.is_file())

    def test_batch_scoring_rejects_invalid_schema(self) -> None:
        self._write_features(invalid_schema=True)
        with patch("src.inference.lightgbm.Booster", _FakeBooster):
            with self.assertRaises(BatchScoringError) as context:
                score_snapshots(
                    self.input_path,
                    self.output_path,
                    self.model_path,
                    self.calibrator_path,
                    self.module8_report_path,
                    batch_size=100,
                    memory_limit="512MB",
                    threads=1,
                    temp_dir=self.root / "duckdb_temp",
                )
        self.assertIn("schema mismatch", str(context.exception))


if __name__ == "__main__":
    unittest.main()
