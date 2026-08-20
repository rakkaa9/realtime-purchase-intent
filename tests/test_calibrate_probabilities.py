from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import joblib
import numpy as np

from src.calibrate_probabilities import (
    METHOD_PREDICTION_COLUMNS,
    CalibrationError,
    apply_calibrator,
    calibrate_probabilities,
    write_report,
)


class CalibrateProbabilitiesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.raw_predictions = self.root / "calibration_raw_predictions.parquet"
        self.tree_model = self.root / "lightgbm_raw.txt"
        self.module8_report = self.root / "module8_tree_report.json"
        self.calibrator = self.root / "probability_calibrator.joblib"
        self.selection_predictions = (
            self.root / "calibration_method_predictions.parquet"
        )
        self.tree_model.write_text("synthetic tree model", encoding="utf-8")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_inputs(
        self,
        probability: np.ndarray,
        target: np.ndarray,
        *,
        invalid_schema: bool = False,
    ) -> None:
        rows = len(target)
        base_ms = 1_600_000_000_000
        connection = duckdb.connect(database=":memory:")
        try:
            if invalid_schema:
                connection.execute(
                    """
                    CREATE TABLE raw_predictions (
                        snapshot_id BIGINT,
                        timestamp_ms BIGINT,
                        target_purchase_15m UTINYINT,
                        raw_probability DOUBLE
                    )
                    """
                )
                values = [
                    (
                        index + 1,
                        base_ms + (index + 1) * 60_000,
                        int(target[index]),
                        float(probability[index]),
                    )
                    for index in range(rows)
                ]
                connection.executemany(
                    "INSERT INTO raw_predictions VALUES (?, ?, ?, ?)", values
                )
            else:
                connection.execute(
                    """
                    CREATE TABLE raw_predictions (
                        snapshot_id BIGINT,
                        timestamp_ms BIGINT,
                        split VARCHAR,
                        target_purchase_15m UTINYINT,
                        raw_probability DOUBLE
                    )
                    """
                )
                values = [
                    (
                        index + 1,
                        base_ms + (index + 1) * 60_000,
                        "calibration",
                        int(target[index]),
                        float(probability[index]),
                    )
                    for index in range(rows)
                ]
                connection.executemany(
                    "INSERT INTO raw_predictions VALUES (?, ?, ?, ?, ?)", values
                )
            connection.execute(
                f"COPY raw_predictions TO '{self.raw_predictions.as_posix()}' "
                "(FORMAT PARQUET)"
            )
        finally:
            connection.close()

        report = {
            "status": "PASS",
            "all_invariants_passed": True,
            "selection": {
                "candidate_accepted_as_final_raw_model": True,
                "selected_candidate": "synthetic_31_leaves",
                "selected_best_iteration": 12,
            },
            "calibration_prediction_output_checks": {"rows": rows},
            "test_policy": {"test_predictions_generated": False},
        }
        self.module8_report.write_text(
            json.dumps(report), encoding="utf-8"
        )

    def _run(self) -> dict[str, object]:
        return calibrate_probabilities(
            self.raw_predictions,
            self.tree_model,
            self.module8_report,
            self.calibrator,
            self.selection_predictions,
            batch_size=500,
            memory_limit="512MB",
            threads=1,
            temp_dir=self.root / "duckdb_temp",
        )

    def test_miscalibrated_probabilities_select_a_calibrator(self) -> None:
        rows = 6000
        rng = np.random.default_rng(42)
        score = ((np.arange(rows) % 1000) + 0.5) / 1000.0
        true_probability = 0.02 + 0.50 * score
        raw_probability = true_probability**2
        target = rng.binomial(1, true_probability).astype(np.uint8)
        self._write_inputs(raw_probability, target)

        report = self._run()

        self.assertEqual(report["status"], "PASS")
        self.assertIn(report["selection"]["selected_method"], ("platt", "isotonic"))
        self.assertTrue(report["all_invariants_passed"])
        self.assertFalse(report["test_policy"]["test_predictions_generated"])
        self.assertEqual(
            report["prediction_output_checks"]["write_mode"],
            "temporary CSV + DuckDB bulk COPY",
        )
        self.assertTrue(self.calibrator.is_file())
        self.assertTrue(self.selection_predictions.is_file())

        bundle = joblib.load(self.calibrator)
        calibrated = apply_calibrator(bundle, np.array([0.01, 0.10, 0.30]))
        self.assertEqual(calibrated.shape, (3,))
        self.assertTrue(np.all((calibrated >= 0) & (calibrated <= 1)))

        connection = duckdb.connect(database=":memory:")
        try:
            output_columns = [
                row[0]
                for row in connection.execute(
                    f"DESCRIBE SELECT * FROM "
                    f"read_parquet('{self.selection_predictions.as_posix()}')"
                ).fetchall()
            ]
        finally:
            connection.close()
        self.assertEqual(output_columns, METHOD_PREDICTION_COLUMNS)

        json_path, markdown_path = write_report(report, self.root / "outputs")
        self.assertTrue(json_path.is_file())
        self.assertIn("状态：**PASS**", markdown_path.read_text(encoding="utf-8"))

    def test_already_calibrated_constant_probability_retains_identity(self) -> None:
        rows = 4000
        raw_probability = np.full(rows, 0.10, dtype=np.float64)
        target = (np.arange(rows) % 10 == 0).astype(np.uint8)
        self._write_inputs(raw_probability, target)

        report = self._run()

        self.assertEqual(report["selection"]["selected_method"], "identity")
        self.assertTrue(report["selection"]["selected_method_is_identity"])
        bundle = joblib.load(self.calibrator)
        values = np.array([0.01, 0.10, 0.80])
        np.testing.assert_allclose(apply_calibrator(bundle, values), values)

    def test_invalid_prediction_schema_is_rejected(self) -> None:
        probability = np.full(100, 0.10, dtype=np.float64)
        target = (np.arange(100) % 10 == 0).astype(np.uint8)
        self._write_inputs(probability, target, invalid_schema=True)

        with self.assertRaises(CalibrationError):
            self._run()

    def test_existing_outputs_require_explicit_overwrite(self) -> None:
        rows = 4000
        raw_probability = np.full(rows, 0.10, dtype=np.float64)
        target = (np.arange(rows) % 10 == 0).astype(np.uint8)
        self._write_inputs(raw_probability, target)
        self.calibrator.write_bytes(b"existing")

        with self.assertRaises(FileExistsError):
            self._run()


if __name__ == "__main__":
    unittest.main()
