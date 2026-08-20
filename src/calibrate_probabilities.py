"""Select and fit the module 9 probability calibrator.

The frozen module 8 LightGBM predictions are split chronologically into an
earlier calibrator-fit period and a later method-selection period, with a
15-minute purge between them. Identity, Platt scaling, and isotonic regression
are compared on the later period. The selected method is then refit on the full
module 8 calibration period. The reserved test split is never accessed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
import tempfile
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

try:
    from .build_time_splits import MAIN_HORIZON_MS
    from .train_baseline import evaluate_probabilities
except ImportError:
    from build_time_splits import MAIN_HORIZON_MS
    from train_baseline import evaluate_probabilities


CALIBRATION_INPUT_COLUMNS = [
    "snapshot_id",
    "timestamp_ms",
    "split",
    "target_purchase_15m",
    "raw_probability",
]
METHOD_PREDICTION_COLUMNS = [
    "snapshot_id",
    "timestamp_ms",
    "calibration_stage",
    "target_purchase_15m",
    "raw_probability",
    "identity_probability",
    "platt_probability",
    "isotonic_probability",
    "selected_method",
    "selected_probability",
]
METHODS = ("identity", "platt", "isotonic")
DEFAULT_FIT_FRACTION = 0.50
PROBABILITY_CLIP_EPSILON = 1e-12
MIN_LOG_LOSS_IMPROVEMENT = 1e-4
MAX_ROC_AUC_DROP = 0.002
MAX_AP_DROP = 0.005


class CalibrationError(RuntimeError):
    """Raised when calibration cannot be performed without invalid evidence."""


def _sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _columns(connection: duckdb.DuckDBPyConnection, relation: str) -> list[str]:
    return [row[0] for row in connection.execute(f"DESCRIBE {relation}").fetchall()]


def _fetch_one_dict(connection: duckdb.DuckDBPyConnection, query: str) -> dict[str, Any]:
    cursor = connection.execute(query)
    row = cursor.fetchone()
    if row is None:
        return {}
    columns = [item[0] for item in cursor.description]
    return dict(zip(columns, row, strict=True))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_module8_report(path: Path, expected_rows: int) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing module 8 report: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    try:
        status = report["status"]
        invariants = report["all_invariants_passed"]
        accepted = report["selection"]["candidate_accepted_as_final_raw_model"]
        prediction_rows = report["calibration_prediction_output_checks"]["rows"]
        test_generated = report["test_policy"]["test_predictions_generated"]
    except (KeyError, TypeError) as exc:
        raise CalibrationError("Module 8 report is missing required fields.") from exc
    invalid = {
        "module8_status_is_not_pass": status != "PASS",
        "module8_invariants_failed": not bool(invariants),
        "module8_candidate_not_accepted": not bool(accepted),
        "module8_calibration_row_mismatch": int(prediction_rows) != expected_rows,
        "module8_test_predictions_already_generated": bool(test_generated),
    }
    invalid = {key: value for key, value in invalid.items() if value}
    if invalid:
        raise CalibrationError(
            "Module 8 report failed calibration prerequisites: "
            + json.dumps(invalid, ensure_ascii=False)
        )
    return report


def _validate_input(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    columns = _columns(connection, "calibration_raw_predictions")
    if columns != CALIBRATION_INPUT_COLUMNS:
        raise CalibrationError(
            "Module 8 calibration prediction schema mismatch. "
            f"Expected {CALIBRATION_INPUT_COLUMNS}, got {columns}."
        )
    checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
            COUNT(*) FILTER (WHERE snapshot_id IS NULL)::BIGINT AS null_snapshot_ids,
            COUNT(*) FILTER (WHERE timestamp_ms IS NULL)::BIGINT AS null_timestamps,
            COUNT(*) FILTER (WHERE split <> 'calibration')::BIGINT
                AS invalid_split_names,
            COUNT(*) FILTER (
                WHERE target_purchase_15m IS NULL
                   OR target_purchase_15m NOT IN (0, 1)
            )::BIGINT AS invalid_targets,
            COUNT(*) FILTER (
                WHERE raw_probability IS NULL
                   OR NOT isfinite(raw_probability)
                   OR raw_probability < 0 OR raw_probability > 1
            )::BIGINT AS invalid_probabilities,
            COUNT(*) FILTER (WHERE target_purchase_15m = 1)::BIGINT AS positives,
            COUNT(*) FILTER (WHERE target_purchase_15m = 0)::BIGINT AS negatives,
            MIN(timestamp_ms)::BIGINT AS start_timestamp_ms,
            MAX(timestamp_ms)::BIGINT AS end_timestamp_ms
        FROM calibration_raw_predictions
        """,
    )
    invalid = {
        "duplicate_snapshot_ids": checks["rows"] - checks["unique_snapshot_ids"],
        "null_snapshot_ids": checks["null_snapshot_ids"],
        "null_timestamps": checks["null_timestamps"],
        "invalid_split_names": checks["invalid_split_names"],
        "invalid_targets": checks["invalid_targets"],
        "invalid_probabilities": checks["invalid_probabilities"],
        "missing_positive_class": checks["positives"] == 0,
        "missing_negative_class": checks["negatives"] == 0,
    }
    invalid = {key: value for key, value in invalid.items() if value}
    if invalid:
        raise CalibrationError(
            "Module 8 calibration predictions failed validation: "
            + json.dumps(invalid, ensure_ascii=False)
        )
    return checks


def _load_arrays(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, np.ndarray]:
    values = connection.execute(
        """
        SELECT snapshot_id, timestamp_ms, target_purchase_15m, raw_probability
        FROM calibration_raw_predictions
        ORDER BY timestamp_ms, snapshot_id
        """
    ).fetchnumpy()
    arrays = {
        "snapshot_id": np.asarray(values["snapshot_id"], dtype=np.int64),
        "timestamp_ms": np.asarray(values["timestamp_ms"], dtype=np.int64),
        "target": np.asarray(values["target_purchase_15m"], dtype=np.uint8),
        "raw_probability": np.asarray(values["raw_probability"], dtype=np.float64),
    }
    if len(arrays["target"]) == 0:
        raise CalibrationError("No calibration predictions were loaded.")
    return arrays


def _split_calibration(
    arrays: dict[str, np.ndarray], fit_fraction: float
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not 0 < fit_fraction < 1:
        raise ValueError("fit_fraction must be between 0 and 1.")
    timestamps = arrays["timestamp_ms"]
    boundary_ms = int(np.quantile(timestamps, fit_fraction, method="higher"))
    purge_start_ms = boundary_ms - MAIN_HORIZON_MS
    if not int(timestamps.min()) < purge_start_ms < boundary_ms <= int(timestamps.max()):
        raise CalibrationError(
            "Calibration period is too short to create fit, purge, and selection periods."
        )
    masks = {
        "fit": timestamps < purge_start_ms,
        "purged": (timestamps >= purge_start_ms) & (timestamps < boundary_ms),
        "selection": timestamps >= boundary_ms,
    }
    statistics: list[dict[str, Any]] = []
    for name in ("fit", "purged", "selection"):
        mask = masks[name]
        targets = arrays["target"][mask]
        statistics.append(
            {
                "stage": name,
                "rows": int(np.sum(mask)),
                "positives": int(np.sum(targets)),
                "negatives": int(len(targets) - np.sum(targets)),
                "positive_rate": float(np.mean(targets)) if len(targets) else None,
                "start_timestamp_ms": (
                    int(timestamps[mask].min()) if np.any(mask) else None
                ),
                "end_timestamp_ms": (
                    int(timestamps[mask].max()) if np.any(mask) else None
                ),
            }
        )
    stage_map = {row["stage"]: row for row in statistics}
    violations = {
        "fit_target_windows_touching_selection": int(
            np.sum(
                masks["fit"]
                & (timestamps + MAIN_HORIZON_MS >= boundary_ms)
            )
        ),
        "selection_rows_before_boundary": int(
            np.sum(masks["selection"] & (timestamps < boundary_ms))
        ),
    }
    invariants = {
        "all_rows_are_fit_selection_or_purged": (
            stage_map["fit"]["rows"]
            + stage_map["purged"]["rows"]
            + stage_map["selection"]["rows"]
            == len(timestamps)
        ),
        "fit_has_both_classes": (
            stage_map["fit"]["positives"] > 0
            and stage_map["fit"]["negatives"] > 0
        ),
        "selection_has_both_classes": (
            stage_map["selection"]["positives"] > 0
            and stage_map["selection"]["negatives"] > 0
        ),
        "fit_target_windows_end_before_selection": (
            violations["fit_target_windows_touching_selection"] == 0
        ),
        "selection_timestamps_follow_boundary": (
            violations["selection_rows_before_boundary"] == 0
        ),
    }
    if not all(invariants.values()):
        raise CalibrationError(
            "Module 9 time split invariants failed: "
            + json.dumps(invariants, ensure_ascii=False)
        )
    audit = {
        "fit_fraction": fit_fraction,
        "selection_start_timestamp_ms": boundary_ms,
        "selection_start_time_utc": datetime.fromtimestamp(
            boundary_ms / 1000, tz=UTC
        ),
        "purge_start_timestamp_ms": purge_start_ms,
        "purge_start_time_utc": datetime.fromtimestamp(
            purge_start_ms / 1000, tz=UTC
        ),
        "purge_horizon_ms": MAIN_HORIZON_MS,
        "statistics": statistics,
        "violations": violations,
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
    }
    return audit, masks


def _clip_probability(probability: np.ndarray) -> np.ndarray:
    return np.clip(
        np.asarray(probability, dtype=np.float64),
        PROBABILITY_CLIP_EPSILON,
        1.0 - PROBABILITY_CLIP_EPSILON,
    )


def _logit_feature(probability: np.ndarray) -> np.ndarray:
    clipped = _clip_probability(probability)
    return (np.log(clipped) - np.log1p(-clipped)).reshape(-1, 1)


def _fit_platt(
    raw_probability: np.ndarray, target: np.ndarray, random_seed: int
) -> LogisticRegression:
    estimator = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=1000,
        class_weight=None,
        random_state=random_seed,
    )
    estimator.fit(_logit_feature(raw_probability), target)
    return estimator


def _fit_isotonic(
    raw_probability: np.ndarray, target: np.ndarray
) -> IsotonicRegression:
    estimator = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        increasing=True,
        out_of_bounds="clip",
    )
    estimator.fit(raw_probability, target)
    return estimator


def _predict_method(
    method: str,
    estimator: Any,
    raw_probability: np.ndarray,
) -> np.ndarray:
    if method == "identity":
        result = np.asarray(raw_probability, dtype=np.float64).copy()
    elif method == "platt":
        result = estimator.predict_proba(_logit_feature(raw_probability))[:, 1]
    elif method == "isotonic":
        result = estimator.predict(raw_probability)
    else:
        raise ValueError(f"Unknown calibration method: {method}")
    result = np.asarray(result, dtype=np.float64)
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise CalibrationError(f"{method} produced invalid probabilities.")
    return result


def apply_calibrator(bundle: dict[str, Any], raw_probability: np.ndarray) -> np.ndarray:
    required = {"selected_method", "estimator", "probability_clip_epsilon"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("Calibration bundle is incomplete.")
    probability = np.asarray(raw_probability, dtype=np.float64)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Raw probabilities must be finite and between 0 and 1.")
    return _predict_method(bundle["selected_method"], bundle["estimator"], probability)


def _method_parameters(method: str, estimator: Any) -> dict[str, Any]:
    if method == "identity":
        return {"parameters": 0, "description": "raw LightGBM probability"}
    if method == "platt":
        return {
            "parameters": 2,
            "coefficient": float(estimator.coef_[0, 0]),
            "intercept": float(estimator.intercept_[0]),
            "input": "logit(raw_probability)",
        }
    return {
        "parameters": int(len(estimator.X_thresholds_)),
        "threshold_count": int(len(estimator.X_thresholds_)),
        "minimum_output": float(np.min(estimator.y_thresholds_)),
        "maximum_output": float(np.max(estimator.y_thresholds_)),
    }


def _quality_gates(
    method: str,
    metrics: dict[str, Any],
    identity: dict[str, Any],
    estimator: Any,
) -> dict[str, bool]:
    if method == "identity":
        return {
            "reference_method": True,
            "probabilities_are_monotonic": True,
        }
    monotonic = True
    if method == "platt":
        monotonic = float(estimator.coef_[0, 0]) > 0
    elif method == "isotonic":
        monotonic = bool(np.all(np.diff(estimator.y_thresholds_) >= 0))
    return {
        "log_loss_improves_by_at_least_0_0001": (
            identity["log_loss"] - metrics["log_loss"]
            >= MIN_LOG_LOSS_IMPROVEMENT
        ),
        "brier_score_improves": metrics["brier_score"] < identity["brier_score"],
        "ece_improves": (
            metrics["expected_calibration_error_10_equal_frequency_bins"]
            < identity["expected_calibration_error_10_equal_frequency_bins"]
        ),
        "mean_probability_bias_improves": (
            abs(metrics["mean_predicted_probability"] - metrics["prevalence"])
            < abs(identity["mean_predicted_probability"] - identity["prevalence"])
        ),
        "roc_auc_drop_within_limit": (
            metrics["roc_auc"] >= identity["roc_auc"] - MAX_ROC_AUC_DROP
        ),
        "average_precision_drop_within_limit": (
            metrics["average_precision"]
            >= identity["average_precision"] - MAX_AP_DROP
        ),
        "probabilities_are_monotonic": monotonic,
    }


def _atomic_joblib_dump(bundle: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-",
        suffix=output_path.suffix,
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(name)
    temporary_path.unlink()
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_selection_predictions(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
    arrays: dict[str, np.ndarray],
    selection_mask: np.ndarray,
    probabilities: dict[str, np.ndarray],
    selected_method: str,
    batch_size: int,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selection_ids = arrays["snapshot_id"][selection_mask]
    selection_timestamps = arrays["timestamp_ms"][selection_mask]
    selection_target = arrays["target"][selection_mask]
    selection_raw = arrays["raw_probability"][selection_mask]
    selected_probability = probabilities[selected_method]
    csv_descriptor, csv_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-", suffix=".csv", dir=output_path.parent
    )
    csv_path = Path(csv_name)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-", suffix=".parquet", dir=output_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(name)
    temporary_path.unlink()
    try:
        with os.fdopen(csv_descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(METHOD_PREDICTION_COLUMNS)
            for start in range(0, len(selection_target), batch_size):
                end = min(start + batch_size, len(selection_target))
                writer.writerows(
                    zip(
                        selection_ids[start:end],
                        selection_timestamps[start:end],
                        ["selection"] * (end - start),
                        selection_target[start:end],
                        selection_raw[start:end],
                        probabilities["identity"][start:end],
                        probabilities["platt"][start:end],
                        probabilities["isotonic"][start:end],
                        [selected_method] * (end - start),
                        selected_probability[start:end],
                        strict=True,
                    )
                )
        connection.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE method_prediction_work AS
            SELECT
                snapshot_id::BIGINT AS snapshot_id,
                timestamp_ms::BIGINT AS timestamp_ms,
                calibration_stage::VARCHAR AS calibration_stage,
                target_purchase_15m::UTINYINT AS target_purchase_15m,
                raw_probability::DOUBLE AS raw_probability,
                identity_probability::DOUBLE AS identity_probability,
                platt_probability::DOUBLE AS platt_probability,
                isotonic_probability::DOUBLE AS isotonic_probability,
                selected_method::VARCHAR AS selected_method,
                selected_probability::DOUBLE AS selected_probability
            FROM read_csv_auto({_sql_string(csv_path.as_posix())}, header = true)
            """
        )
        output_columns = _columns(connection, "method_prediction_work")
        if output_columns != METHOD_PREDICTION_COLUMNS:
            raise CalibrationError(
                "Method prediction schema mismatch. "
                f"Expected {METHOD_PREDICTION_COLUMNS}, got {output_columns}."
            )
        connection.execute(
            f"""
            COPY (
                SELECT * FROM method_prediction_work ORDER BY timestamp_ms, snapshot_id
            ) TO {_sql_string(temporary_path.as_posix())}
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        checks = _fetch_one_dict(
            connection,
            f"""
            SELECT
                COUNT(*)::BIGINT AS rows,
                COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
                COUNT(*) FILTER (
                    WHERE calibration_stage <> 'selection'
                       OR selected_method <> {_sql_string(selected_method)}
                )::BIGINT AS invalid_stage_or_method,
                COUNT(*) FILTER (
                    WHERE selected_probability IS NULL
                       OR NOT isfinite(selected_probability)
                       OR selected_probability < 0 OR selected_probability > 1
                )::BIGINT AS invalid_selected_probabilities
            FROM read_parquet({_sql_string(temporary_path.as_posix())})
            """,
        )
        checks["columns"] = output_columns
        checks["write_mode"] = "temporary CSV + DuckDB bulk COPY"
        if (
            checks["rows"] != len(selection_target)
            or checks["unique_snapshot_ids"] != len(selection_target)
            or checks["invalid_stage_or_method"]
            or checks["invalid_selected_probabilities"]
        ):
            raise CalibrationError(
                "Written method-selection predictions failed validation: "
                + json.dumps(checks, ensure_ascii=False)
            )
        os.replace(temporary_path, output_path)
        return checks
    finally:
        if csv_path.exists():
            csv_path.unlink()
        if temporary_path.exists():
            temporary_path.unlink()


def calibrate_probabilities(
    calibration_prediction_path: Path,
    tree_model_path: Path,
    module8_report_path: Path,
    calibrator_output: Path,
    selection_prediction_output: Path,
    *,
    fit_fraction: float = DEFAULT_FIT_FRACTION,
    batch_size: int = 50_000,
    random_seed: int = 42,
    memory_limit: str = "2GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    calibration_prediction_path = calibration_prediction_path.resolve()
    tree_model_path = tree_model_path.resolve()
    module8_report_path = module8_report_path.resolve()
    calibrator_output = calibrator_output.resolve()
    selection_prediction_output = selection_prediction_output.resolve()
    for path in (
        calibration_prediction_path,
        tree_model_path,
        module8_report_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
    existing = [
        path for path in (calibrator_output, selection_prediction_output) if path.exists()
    ]
    if existing and not overwrite:
        raise FileExistsError(
            "Module 9 output already exists. Use --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )
    if batch_size < 100:
        raise ValueError("batch_size must be at least 100.")
    if not re.fullmatch(r"[1-9][0-9]*(?:MB|GB)", memory_limit.upper()):
        raise ValueError("memory_limit must look like '512MB' or '2GB'.")
    if threads is None:
        threads = max(1, min(8, os.cpu_count() or 1))
    if threads < 1:
        raise ValueError("threads must be at least 1.")
    if temp_dir is None:
        temp_dir = calibration_prediction_path.parent.parent / "interim" / "duckdb_temp"
    temp_dir = temp_dir.resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"SET memory_limit = {_sql_string(memory_limit.upper())}")
        connection.execute(f"SET threads = {threads}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET temp_directory = {_sql_string(temp_dir.as_posix())}")
        connection.execute(
            f"CREATE TEMP VIEW calibration_raw_predictions AS SELECT * FROM "
            f"read_parquet({_sql_string(calibration_prediction_path.as_posix())})"
        )

        print("[1/6] Validating module 8 calibration inputs ...", flush=True)
        input_checks = _validate_input(connection)
        module8_report = _load_module8_report(
            module8_report_path, input_checks["rows"]
        )
        tree_model_sha256 = _file_sha256(tree_model_path)
        arrays = _load_arrays(connection)

        print("[2/6] Splitting calibration into fit and selection periods ...", flush=True)
        split_audit, masks = _split_calibration(arrays, fit_fraction)
        fit_raw = arrays["raw_probability"][masks["fit"]]
        fit_target = arrays["target"][masks["fit"]]
        selection_raw = arrays["raw_probability"][masks["selection"]]
        selection_target = arrays["target"][masks["selection"]]

        print("[3/6] Fitting Platt and isotonic candidates ...", flush=True)
        fit_estimators = {
            "identity": None,
            "platt": _fit_platt(fit_raw, fit_target, random_seed),
            "isotonic": _fit_isotonic(fit_raw, fit_target),
        }

        print("[4/6] Comparing methods on the later selection period ...", flush=True)
        selection_probabilities = {
            method: _predict_method(method, estimator, selection_raw)
            for method, estimator in fit_estimators.items()
        }
        method_results: list[dict[str, Any]] = []
        identity_metrics = evaluate_probabilities(
            selection_target, selection_probabilities["identity"]
        )
        for method in METHODS:
            metrics = (
                identity_metrics
                if method == "identity"
                else evaluate_probabilities(
                    selection_target, selection_probabilities[method]
                )
            )
            gates = _quality_gates(
                method, metrics, identity_metrics, fit_estimators[method]
            )
            method_results.append(
                {
                    "method": method,
                    "fit_parameters": _method_parameters(
                        method, fit_estimators[method]
                    ),
                    "selection_metrics": metrics,
                    "quality_gates": gates,
                    "all_quality_gates_passed": (
                        method == "identity" or all(gates.values())
                    ),
                }
            )
        passing_calibrators = [
            row
            for row in method_results
            if row["method"] != "identity" and row["all_quality_gates_passed"]
        ]
        if passing_calibrators:
            selected_row = min(
                passing_calibrators,
                key=lambda row: (
                    row["selection_metrics"]["log_loss"],
                    row["selection_metrics"]["brier_score"],
                ),
            )
            selection_reason = (
                "lowest selection log loss among calibrators passing all "
                "probability and ranking gates"
            )
        else:
            selected_row = next(
                row for row in method_results if row["method"] == "identity"
            )
            selection_reason = (
                "no calibrator produced material probability improvement without "
                "violating a gate; retain raw LightGBM probability"
            )
        selected_method = selected_row["method"]

        print("[5/6] Refitting the selected method on the full calibration period ...", flush=True)
        if selected_method == "identity":
            final_estimator = None
        elif selected_method == "platt":
            final_estimator = _fit_platt(
                arrays["raw_probability"], arrays["target"], random_seed
            )
        else:
            final_estimator = _fit_isotonic(
                arrays["raw_probability"], arrays["target"]
            )
        final_parameters = _method_parameters(selected_method, final_estimator)
        bundle = {
            "bundle_name": "lightgbm_probability_calibrator",
            "created_at_utc": datetime.now(tz=UTC).isoformat(),
            "selected_method": selected_method,
            "estimator": final_estimator,
            "probability_clip_epsilon": PROBABILITY_CLIP_EPSILON,
            "input_probability": "module 8 LightGBM raw probability",
            "base_tree_model_sha256": tree_model_sha256,
            "base_tree_candidate": module8_report["selection"]["selected_candidate"],
            "base_tree_best_iteration": module8_report["selection"][
                "selected_best_iteration"
            ],
            "fit_rows": int(len(arrays["target"])),
            "fit_positives": int(np.sum(arrays["target"])),
            "fit_start_timestamp_ms": int(arrays["timestamp_ms"].min()),
            "fit_end_timestamp_ms": int(arrays["timestamp_ms"].max()),
            "random_seed": random_seed,
            "scikit_learn_version": sklearn.__version__,
            "final_parameters": final_parameters,
        }
        _atomic_joblib_dump(bundle, calibrator_output)

        print("[6/6] Writing honest method-selection predictions and audit ...", flush=True)
        prediction_output_checks = _write_selection_predictions(
            connection,
            selection_prediction_output,
            arrays,
            masks["selection"],
            selection_probabilities,
            selected_method,
            batch_size,
        )
    finally:
        connection.close()

    selected_selection_probability = selection_probabilities[selected_method]
    invariants = {
        "module8_inputs_passed": True,
        "calibration_time_split_passed": split_audit["all_invariants_passed"],
        "methods_fit_without_test_data": True,
        "selection_predictions_cover_selection_period": (
            prediction_output_checks["rows"] == int(np.sum(masks["selection"]))
        ),
        "selected_probabilities_are_finite_and_bounded": (
            np.isfinite(selected_selection_probability).all()
            and np.all(
                (selected_selection_probability >= 0)
                & (selected_selection_probability <= 1)
            )
        ),
        "final_calibrator_refit_on_full_calibration_only": True,
        "saved_calibrator_exists": calibrator_output.is_file(),
        "test_predictions_not_generated": True,
    }
    report = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "status": "PASS" if all(invariants.values()) else "FAIL",
        "runtime": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
        },
        "settings": {
            "candidate_methods": list(METHODS),
            "fit_fraction": fit_fraction,
            "purge_horizon_ms": MAIN_HORIZON_MS,
            "probability_clip_epsilon": PROBABILITY_CLIP_EPSILON,
            "minimum_log_loss_improvement": MIN_LOG_LOSS_IMPROVEMENT,
            "maximum_roc_auc_drop": MAX_ROC_AUC_DROP,
            "maximum_average_precision_drop": MAX_AP_DROP,
            "selection_metric": "selection-period log loss after all gates pass",
            "class_weight": None,
            "random_seed": random_seed,
            "memory_limit": memory_limit.upper(),
            "threads": threads,
        },
        "inputs": {
            "calibration_raw_predictions": str(calibration_prediction_path),
            "tree_model": str(tree_model_path),
            "tree_model_sha256": tree_model_sha256,
            "module8_report": str(module8_report_path),
        },
        "outputs": {
            "calibrator": str(calibrator_output),
            "method_selection_predictions": str(selection_prediction_output),
            "calibrator_size_mb": round(
                calibrator_output.stat().st_size / 1024**2, 6
            ),
        },
        "input_checks": input_checks,
        "module8_model_reference": {
            "selected_candidate": module8_report["selection"]["selected_candidate"],
            "selected_best_iteration": module8_report["selection"][
                "selected_best_iteration"
            ],
            "candidate_accepted": module8_report["selection"][
                "candidate_accepted_as_final_raw_model"
            ],
            "test_predictions_generated": module8_report["test_policy"][
                "test_predictions_generated"
            ],
        },
        "calibration_time_split": split_audit,
        "method_results": method_results,
        "selection": {
            "selected_method": selected_method,
            "selection_reason": selection_reason,
            "selected_selection_metrics": selected_row["selection_metrics"],
            "selected_quality_gates": selected_row["quality_gates"],
            "selected_method_is_identity": selected_method == "identity",
        },
        "final_refit": {
            "rows": int(len(arrays["target"])),
            "positives": int(np.sum(arrays["target"])),
            "start_timestamp_ms": int(arrays["timestamp_ms"].min()),
            "end_timestamp_ms": int(arrays["timestamp_ms"].max()),
            "method": selected_method,
            "parameters": final_parameters,
            "in_sample_metrics_reported": False,
            "reason": (
                "the final calibrator is fit on all calibration rows; its honest "
                "evaluation is reserved for the untouched test period"
            ),
        },
        "prediction_output_checks": prediction_output_checks,
        "test_policy": {
            "test_predictions_generated": False,
            "reason": (
                "reserve test for one final raw-versus-calibrated evaluation after "
                "the calibration method is fixed"
            ),
        },
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
    }
    if not report["all_invariants_passed"]:
        raise CalibrationError(
            "Module 9 invariants failed: "
            + json.dumps(invariants, ensure_ascii=False)
        )
    return _json_safe(report)


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "通过" if value else "失败"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.6f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    stage_rows = "\n".join(
        "| {stage} | {rows} | {positives} | {rate} |".format(
            stage=row["stage"],
            rows=_fmt(row["rows"]),
            positives=_fmt(row["positives"]),
            rate=(
                f"{row['positive_rate']:.4%}"
                if row["positive_rate"] is not None
                else "—"
            ),
        )
        for row in report["calibration_time_split"]["statistics"]
    )
    method_rows = "\n".join(
        "| {method} | {loss:.6f} | {brier:.6f} | {ece:.6f} | {ap:.6f} | {auc:.6f} | {passed} |".format(
            method=row["method"],
            loss=row["selection_metrics"]["log_loss"],
            brier=row["selection_metrics"]["brier_score"],
            ece=row["selection_metrics"][
                "expected_calibration_error_10_equal_frequency_bins"
            ],
            ap=row["selection_metrics"]["average_precision"],
            auc=row["selection_metrics"]["roc_auc"],
            passed=(
                "基准"
                if row["method"] == "identity"
                else ("通过" if row["all_quality_gates_passed"] else "未通过")
            ),
        )
        for row in report["method_results"]
    )
    gate_rows = "\n".join(
        f"| `{name}` | {_fmt(passed)} |"
        for name, passed in report["selection"]["selected_quality_gates"].items()
    )
    invariant_rows = "\n".join(
        f"| `{name}` | {_fmt(passed)} |"
        for name, passed in report["invariants"].items()
    )
    return f"""# 模块 9：概率校准报告

状态：**{report['status']}**  
生成时间（UTC）：{report['generated_at_utc']}  
运行时间：{_fmt(report['elapsed_seconds'])} 秒

## 1. 校准数据的时间外选择

| 阶段 | 快照数 | 正例数 | 正例率 |
| --- | ---: | ---: | ---: |
{stage_rows}

- 方法选择段开始：{report['calibration_time_split']['selection_start_time_utc']}
- 边界清除窗口：15分钟
- 测试集：未访问

## 2. 方法比较

| 方法 | Log Loss | Brier | ECE | AP | ROC-AUC | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
{method_rows}

最终选择：**{report['selection']['selected_method']}**  
理由：{report['selection']['selection_reason']}

## 3. 选中方法门槛

| 检查 | 结果 |
| --- | --- |
{gate_rows}

最终校准器使用全部 {_fmt(report['final_refit']['rows'])} 条校准数据重新拟合。由于这些数据参与了拟合，本报告不展示重拟合后的同样本指标；最终可信指标将在测试集上一次性评价。

## 4. 工程不变量

| 检查 | 结果 |
| --- | --- |
{invariant_rows}

模块9没有生成任何测试集预测。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module9_calibration_report.json"
    markdown_path = report_dir / "module9_calibration_report.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibration-predictions",
        type=Path,
        default=Path("data/processed/calibration_raw_predictions.parquet"),
    )
    parser.add_argument(
        "--tree-model", type=Path, default=Path("models/lightgbm_raw.txt")
    )
    parser.add_argument(
        "--module8-report",
        type=Path,
        default=Path("outputs/module8_tree_report.json"),
    )
    parser.add_argument(
        "--calibrator-output",
        type=Path,
        default=Path("models/probability_calibrator.joblib"),
    )
    parser.add_argument(
        "--selection-predictions-output",
        type=Path,
        default=Path("data/processed/calibration_method_predictions.parquet"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--fit-fraction", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--memory-limit", default="2GB")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = calibrate_probabilities(
            args.calibration_predictions,
            args.tree_model,
            args.module8_report,
            args.calibrator_output,
            args.selection_predictions_output,
            fit_fraction=args.fit_fraction,
            batch_size=args.batch_size,
            random_seed=args.random_seed,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (
        CalibrationError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
        json.JSONDecodeError,
        duckdb.Error,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Status: {report['status']}")
    print(f"Selected method: {report['selection']['selected_method']}")
    print(f"Calibrator: {report['outputs']['calibrator']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
