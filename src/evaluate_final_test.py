"""Run the single, frozen module 10 evaluation on the reserved test period."""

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
import lightgbm
import numpy as np

try:
    from .build_behavior_features import IDENTIFIER_COLUMNS
    from .build_item_features import BEHAVIOR_FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS
    from .calibrate_probabilities import apply_calibrator
    from .train_baseline import evaluate_probabilities
    from .train_tree_model import (
        EXPECTED_FEATURE_COLUMNS,
        RAW_FEATURE_COLUMNS,
        STAGE_ASSIGNMENT_COLUMNS,
    )
except ImportError:
    from build_behavior_features import IDENTIFIER_COLUMNS
    from build_item_features import BEHAVIOR_FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS
    from calibrate_probabilities import apply_calibrator
    from train_baseline import evaluate_probabilities
    from train_tree_model import (
        EXPECTED_FEATURE_COLUMNS,
        RAW_FEATURE_COLUMNS,
        STAGE_ASSIGNMENT_COLUMNS,
    )


PREDICTION_COLUMNS = [
    "snapshot_id",
    "timestamp_ms",
    "target_purchase_15m",
    "raw_probability",
    "final_probability",
    "selected_calibration_method",
]
DEFAULT_MIN_SEGMENT_POSITIVES = 50
DEFAULT_MIN_SEGMENT_NEGATIVES = 50
DEFAULT_TIME_SLICES = 5
MAX_AUC_ABSOLUTE_DROP = 0.03
MAX_AP_RELATIVE_DROP = 0.20
MAX_ECE = 0.005


class FinalTestError(RuntimeError):
    """Raised when the sealed test evaluation cannot be performed safely."""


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


def _load_json(path: Path, name: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise FinalTestError(f"{name} must contain a JSON object.")
    return value


def _validate_upstream(
    module8: dict[str, Any],
    module9: dict[str, Any],
    calibrator: dict[str, Any],
    model_sha256: str,
) -> dict[str, Any]:
    try:
        checks = {
            "module8_status_passed": module8["status"] == "PASS",
            "module8_invariants_passed": bool(module8["all_invariants_passed"]),
            "module8_model_accepted": bool(
                module8["selection"]["candidate_accepted_as_final_raw_model"]
            ),
            "module8_test_was_sealed": not bool(
                module8["test_policy"]["test_predictions_generated"]
            ),
            "module9_status_passed": module9["status"] == "PASS",
            "module9_invariants_passed": bool(module9["all_invariants_passed"]),
            "module9_test_was_sealed": not bool(
                module9["test_policy"]["test_predictions_generated"]
            ),
            "report_and_bundle_method_match": (
                module9["selection"]["selected_method"]
                == calibrator["selected_method"]
            ),
            "calibrator_is_bound_to_model": (
                calibrator["base_tree_model_sha256"] == model_sha256
            ),
            "module8_and_calibrator_candidate_match": (
                module8["selection"]["selected_candidate"]
                == calibrator["base_tree_candidate"]
            ),
            "module8_and_calibrator_iteration_match": (
                int(module8["selection"]["selected_best_iteration"])
                == int(calibrator["base_tree_best_iteration"])
            ),
        }
    except (KeyError, TypeError) as exc:
        raise FinalTestError("Module 8, module 9, or calibrator metadata is incomplete.") from exc
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise FinalTestError(f"Upstream prerequisites failed: {failed}")
    return checks


def _validate_sources(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    feature_columns = _columns(connection, "snapshot_features")
    assignment_columns = _columns(connection, "stage_assignments")
    if feature_columns != EXPECTED_FEATURE_COLUMNS:
        raise FinalTestError(
            f"Feature schema mismatch. Expected {EXPECTED_FEATURE_COLUMNS}, got {feature_columns}."
        )
    if assignment_columns != STAGE_ASSIGNMENT_COLUMNS:
        raise FinalTestError(
            f"Stage schema mismatch. Expected {STAGE_ASSIGNMENT_COLUMNS}, got {assignment_columns}."
        )
    checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*) FILTER (WHERE assignments.split = 'test')::BIGINT AS test_rows,
            COUNT(DISTINCT assignments.snapshot_id) FILTER (
                WHERE assignments.split = 'test'
            )::BIGINT AS unique_test_snapshot_ids,
            COUNT(*) FILTER (
                WHERE assignments.split = 'test' AND features.snapshot_id IS NULL
            )::BIGINT AS test_rows_without_features,
            COUNT(*) FILTER (
                WHERE assignments.split = 'test'
                  AND assignments.timestamp_ms IS DISTINCT FROM features.timestamp_ms
            )::BIGINT AS timestamp_mismatches,
            COUNT(*) FILTER (
                WHERE assignments.split = 'test'
                  AND assignments.target_purchase_15m NOT IN (0, 1)
            )::BIGINT AS invalid_targets,
            COUNT(*) FILTER (
                WHERE assignments.split = 'test'
                  AND assignments.target_purchase_15m = 1
            )::BIGINT AS positives,
            MIN(assignments.timestamp_ms) FILTER (
                WHERE assignments.split = 'test'
            )::BIGINT AS start_timestamp_ms,
            MAX(assignments.timestamp_ms) FILTER (
                WHERE assignments.split = 'test'
            )::BIGINT AS end_timestamp_ms
        FROM stage_assignments AS assignments
        LEFT JOIN snapshot_features AS features USING (snapshot_id)
        """,
    )
    invalid = {
        "missing_test_rows": checks["test_rows"] == 0,
        "duplicate_test_snapshot_ids": (
            checks["test_rows"] - checks["unique_test_snapshot_ids"]
        ),
        "test_rows_without_features": checks["test_rows_without_features"],
        "timestamp_mismatches": checks["timestamp_mismatches"],
        "invalid_targets": checks["invalid_targets"],
        "missing_positive_class": checks["positives"] == 0,
        "missing_negative_class": checks["positives"] == checks["test_rows"],
    }
    invalid = {key: value for key, value in invalid.items() if value}
    if invalid:
        raise FinalTestError(
            "Test source validation failed: " + json.dumps(invalid, ensure_ascii=False)
        )
    return checks


def _raw_feature_select_sql() -> str:
    return ", ".join(
        f"CAST(features.{column} AS DOUBLE) AS {column}"
        for column in RAW_FEATURE_COLUMNS
    )


def _load_test_arrays(
    connection: duckdb.DuckDBPyConnection,
    expected_rows: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    segment_columns = [
        "current_event_is_addtocart",
        "user_item_prior_trigger_count",
        "user_prior_trigger_count",
        "item_prior_event_count",
        "is_category_missing",
        "is_availability_missing",
    ]
    matrix = np.empty((expected_rows, len(RAW_FEATURE_COLUMNS)), dtype=np.float32)
    arrays = {
        "snapshot_id": np.empty(expected_rows, dtype=np.int64),
        "timestamp_ms": np.empty(expected_rows, dtype=np.int64),
        "target": np.empty(expected_rows, dtype=np.uint8),
    }
    for column in segment_columns:
        arrays[column] = np.empty(expected_rows, dtype=np.float64)
    segment_sql = ", ".join(
        f"CAST(features.{column} AS DOUBLE) AS segment_{column}"
        for column in segment_columns
    )
    cursor = connection.execute(
        f"""
        SELECT
            assignments.snapshot_id,
            assignments.timestamp_ms,
            {_raw_feature_select_sql()},
            assignments.target_purchase_15m,
            {segment_sql}
        FROM stage_assignments AS assignments
        JOIN snapshot_features AS features USING (snapshot_id)
        WHERE assignments.split = 'test'
        ORDER BY assignments.snapshot_id
        """
    )
    offset = 0
    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break
        values = np.asarray(rows, dtype=np.float64)
        end = offset + len(values)
        if end > expected_rows:
            raise FinalTestError("Loaded more test rows than expected.")
        feature_end = 2 + len(RAW_FEATURE_COLUMNS)
        arrays["snapshot_id"][offset:end] = values[:, 0].astype(np.int64)
        arrays["timestamp_ms"][offset:end] = values[:, 1].astype(np.int64)
        matrix[offset:end] = values[:, 2:feature_end].astype(np.float32)
        arrays["target"][offset:end] = values[:, feature_end].astype(np.uint8)
        for index, column in enumerate(segment_columns):
            arrays[column][offset:end] = values[:, feature_end + 1 + index]
        offset = end
    if offset != expected_rows:
        raise FinalTestError(f"Expected {expected_rows} test rows, loaded {offset}.")
    if np.isinf(matrix).any():
        raise FinalTestError("Infinite feature values found in test matrix.")
    arrays["features"] = matrix
    return arrays


def _safe_segment_metrics(
    name: str,
    mask: np.ndarray,
    target: np.ndarray,
    probability: np.ndarray,
    min_positives: int,
    min_negatives: int,
) -> dict[str, Any]:
    rows = int(np.sum(mask))
    positives = int(np.sum(target[mask]))
    negatives = rows - positives
    sufficient = positives >= min_positives and negatives >= min_negatives
    return {
        "segment": name,
        "rows": rows,
        "positives": positives,
        "negatives": negatives,
        "prevalence": positives / rows if rows else None,
        "metrics_are_stable_enough_to_report": sufficient,
        "metrics": evaluate_probabilities(target[mask], probability[mask])
        if sufficient
        else None,
    }


def _segment_results(
    arrays: dict[str, np.ndarray],
    probability: np.ndarray,
    min_positives: int,
    min_negatives: int,
) -> dict[str, list[dict[str, Any]]]:
    target = arrays["target"]
    definitions = {
        "current_event": [
            ("view", arrays["current_event_is_addtocart"] == 0),
            ("addtocart", arrays["current_event_is_addtocart"] == 1),
        ],
        "same_item_history": [
            ("first_trigger_for_user_item", arrays["user_item_prior_trigger_count"] == 0),
            ("repeated_trigger_for_user_item", arrays["user_item_prior_trigger_count"] > 0),
        ],
        "user_history": [
            ("first_eligible_user_trigger", arrays["user_prior_trigger_count"] == 0),
            ("user_has_prior_eligible_trigger", arrays["user_prior_trigger_count"] > 0),
        ],
        "item_history": [
            ("item_has_no_prior_event", arrays["item_prior_event_count"] == 0),
            ("item_has_prior_event", arrays["item_prior_event_count"] > 0),
        ],
        "category_metadata": [
            ("category_known", arrays["is_category_missing"] == 0),
            ("category_missing", arrays["is_category_missing"] == 1),
        ],
        "availability_metadata": [
            ("availability_known", arrays["is_availability_missing"] == 0),
            ("availability_missing", arrays["is_availability_missing"] == 1),
        ],
    }
    return {
        group: [
            _safe_segment_metrics(
                name, mask, target, probability, min_positives, min_negatives
            )
            for name, mask in members
        ]
        for group, members in definitions.items()
    }


def _time_slice_results(
    timestamps: np.ndarray,
    target: np.ndarray,
    probability: np.ndarray,
    slices: int,
    min_positives: int,
    min_negatives: int,
) -> list[dict[str, Any]]:
    order = np.argsort(timestamps, kind="stable")
    results: list[dict[str, Any]] = []
    for index, indices in enumerate(np.array_split(order, slices), start=1):
        mask = np.zeros(len(target), dtype=bool)
        mask[indices] = True
        row = _safe_segment_metrics(
            f"time_slice_{index}", mask, target, probability, min_positives, min_negatives
        )
        row["start_timestamp_ms"] = int(np.min(timestamps[indices]))
        row["end_timestamp_ms"] = int(np.max(timestamps[indices]))
        results.append(row)
    return results


def _quality_alerts(
    test_metrics: dict[str, Any],
    constant_metrics: dict[str, Any],
    calibration_reference: dict[str, Any],
) -> dict[str, Any]:
    auc_drop = calibration_reference["roc_auc"] - test_metrics["roc_auc"]
    ap_relative_drop = (
        calibration_reference["average_precision"] - test_metrics["average_precision"]
    ) / calibration_reference["average_precision"]
    alerts = {
        "roc_auc_drop_exceeds_0_03": auc_drop > MAX_AUC_ABSOLUTE_DROP,
        "average_precision_relative_drop_exceeds_20pct": (
            ap_relative_drop > MAX_AP_RELATIVE_DROP
        ),
        "log_loss_worse_than_test_prevalence_constant": (
            test_metrics["log_loss"] >= constant_metrics["log_loss"]
        ),
        "ece_exceeds_0_005": (
            test_metrics["expected_calibration_error_10_equal_frequency_bins"]
            > MAX_ECE
        ),
    }
    return {
        "reference": "module 8 calibration-period raw results",
        "roc_auc_absolute_drop": auc_drop,
        "average_precision_relative_drop": ap_relative_drop,
        "thresholds": {
            "maximum_roc_auc_absolute_drop": MAX_AUC_ABSOLUTE_DROP,
            "maximum_average_precision_relative_drop": MAX_AP_RELATIVE_DROP,
            "maximum_ece": MAX_ECE,
            "test_log_loss_must_beat_constant_baseline": True,
        },
        "alerts": alerts,
        "any_alert_triggered": any(alerts.values()),
        "interpretation": "diagnostic only; test results must not be used for tuning",
    }


def _write_predictions(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
    arrays: dict[str, np.ndarray],
    raw_probability: np.ndarray,
    final_probability: np.ndarray,
    method: str,
    batch_size: int,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_descriptor, csv_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-", suffix=".csv", dir=output_path.parent
    )
    csv_path = Path(csv_name)
    parquet_descriptor, parquet_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-", suffix=".parquet", dir=output_path.parent
    )
    os.close(parquet_descriptor)
    parquet_path = Path(parquet_name)
    parquet_path.unlink()
    try:
        with os.fdopen(csv_descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(PREDICTION_COLUMNS)
            for start in range(0, len(final_probability), batch_size):
                end = min(start + batch_size, len(final_probability))
                writer.writerows(
                    zip(
                        arrays["snapshot_id"][start:end],
                        arrays["timestamp_ms"][start:end],
                        arrays["target"][start:end],
                        raw_probability[start:end],
                        final_probability[start:end],
                        [method] * (end - start),
                        strict=True,
                    )
                )
        connection.execute(
            f"""
            COPY (
                SELECT
                    snapshot_id::BIGINT AS snapshot_id,
                    timestamp_ms::BIGINT AS timestamp_ms,
                    target_purchase_15m::UTINYINT AS target_purchase_15m,
                    raw_probability::DOUBLE AS raw_probability,
                    final_probability::DOUBLE AS final_probability,
                    selected_calibration_method::VARCHAR
                        AS selected_calibration_method
                FROM read_csv_auto({_sql_string(csv_path.as_posix())}, header = true)
                ORDER BY timestamp_ms, snapshot_id
            ) TO {_sql_string(parquet_path.as_posix())}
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
                    WHERE final_probability IS NULL
                       OR NOT isfinite(final_probability)
                       OR final_probability < 0 OR final_probability > 1
                )::BIGINT AS invalid_probabilities
            FROM read_parquet({_sql_string(parquet_path.as_posix())})
            """,
        )
        checks["columns"] = [
            row[0]
            for row in connection.execute(
                f"DESCRIBE SELECT * FROM read_parquet({_sql_string(parquet_path.as_posix())})"
            ).fetchall()
        ]
        checks["write_mode"] = "temporary CSV + DuckDB bulk COPY"
        if (
            checks["rows"] != len(final_probability)
            or checks["unique_snapshot_ids"] != len(final_probability)
            or checks["invalid_probabilities"]
            or checks["columns"] != PREDICTION_COLUMNS
        ):
            raise FinalTestError(
                "Final prediction output validation failed: "
                + json.dumps(checks, ensure_ascii=False)
            )
        os.replace(parquet_path, output_path)
        return checks
    finally:
        if csv_path.exists():
            csv_path.unlink()
        if parquet_path.exists():
            parquet_path.unlink()


def evaluate_final_test(
    feature_path: Path,
    stage_assignment_path: Path,
    tree_model_path: Path,
    calibrator_path: Path,
    module8_report_path: Path,
    module9_report_path: Path,
    prediction_output: Path,
    *,
    batch_size: int = 50_000,
    min_segment_positives: int = DEFAULT_MIN_SEGMENT_POSITIVES,
    min_segment_negatives: int = DEFAULT_MIN_SEGMENT_NEGATIVES,
    time_slices: int = DEFAULT_TIME_SLICES,
    memory_limit: str = "4GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    paths = [
        feature_path, stage_assignment_path, tree_model_path, calibrator_path,
        module8_report_path, module9_report_path,
    ]
    paths = [path.resolve() for path in paths]
    (
        feature_path, stage_assignment_path, tree_model_path, calibrator_path,
        module8_report_path, module9_report_path,
    ) = paths
    prediction_output = prediction_output.resolve()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
    if prediction_output.exists() and not overwrite:
        raise FileExistsError(
            f"Final test predictions already exist. Use --overwrite only for exact reruns: {prediction_output}"
        )
    if batch_size < 100:
        raise ValueError("batch_size must be at least 100.")
    if min_segment_positives < 1 or min_segment_negatives < 1:
        raise ValueError("Segment class minimums must be positive.")
    if time_slices < 2 or time_slices > 20:
        raise ValueError("time_slices must be between 2 and 20.")
    if not re.fullmatch(r"[1-9][0-9]*(?:MB|GB)", memory_limit.upper()):
        raise ValueError("memory_limit must look like '512MB' or '4GB'.")
    if threads is None:
        threads = max(1, min(8, os.cpu_count() or 1))
    if threads < 1:
        raise ValueError("threads must be at least 1.")
    if temp_dir is None:
        temp_dir = feature_path.parent.parent / "interim" / "duckdb_temp"
    temp_dir = temp_dir.resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    module8 = _load_json(module8_report_path, "module 8 report")
    module9 = _load_json(module9_report_path, "module 9 report")
    calibrator = joblib.load(calibrator_path)
    if not isinstance(calibrator, dict):
        raise FinalTestError("Calibrator bundle must be a dictionary.")
    model_sha256 = _file_sha256(tree_model_path)
    upstream_checks = _validate_upstream(module8, module9, calibrator, model_sha256)
    best_iteration = int(module8["selection"]["selected_best_iteration"])

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"SET memory_limit = {_sql_string(memory_limit.upper())}")
        connection.execute(f"SET threads = {threads}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET temp_directory = {_sql_string(temp_dir.as_posix())}")
        connection.execute(
            f"CREATE TEMP VIEW snapshot_features AS SELECT * FROM read_parquet({_sql_string(feature_path.as_posix())})"
        )
        connection.execute(
            f"CREATE TEMP VIEW stage_assignments AS SELECT * FROM read_parquet({_sql_string(stage_assignment_path.as_posix())})"
        )

        print("[1/6] Validating sealed test inputs and model binding ...", flush=True)
        source_checks = _validate_sources(connection)
        expected_test_rows = int(module8["test_policy"]["test_rows_reserved"])
        if source_checks["test_rows"] != expected_test_rows:
            raise FinalTestError(
                f"Reserved test row count changed: expected {expected_test_rows}, got {source_checks['test_rows']}."
            )

        print("[2/6] Loading the reserved test matrix once ...", flush=True)
        arrays = _load_test_arrays(connection, expected_test_rows, batch_size)

        print("[3/6] Generating frozen LightGBM and final probabilities ...", flush=True)
        booster = lightgbm.Booster(model_file=str(tree_model_path))
        if list(booster.feature_name()) != RAW_FEATURE_COLUMNS:
            raise FinalTestError("Saved LightGBM feature order does not match module 8.")
        prediction_started = time.perf_counter()
        raw_probability = np.asarray(
            booster.predict(arrays["features"], num_iteration=best_iteration),
            dtype=np.float64,
        )
        final_probability = apply_calibrator(calibrator, raw_probability)
        prediction_seconds = time.perf_counter() - prediction_started

        print("[4/6] Computing overall, segment, and time-slice metrics ...", flush=True)
        final_metrics = evaluate_probabilities(arrays["target"], final_probability)
        raw_metrics = evaluate_probabilities(arrays["target"], raw_probability)
        constant_probability = np.full(
            len(arrays["target"]), np.mean(arrays["target"]), dtype=np.float64
        )
        constant_metrics = evaluate_probabilities(arrays["target"], constant_probability)
        segments = _segment_results(
            arrays, final_probability, min_segment_positives, min_segment_negatives
        )
        time_results = _time_slice_results(
            arrays["timestamp_ms"], arrays["target"], final_probability,
            time_slices, min_segment_positives, min_segment_negatives,
        )
        quality_alerts = _quality_alerts(
            final_metrics,
            constant_metrics,
            module8["calibration_period_raw_results"],
        )

        print("[5/6] Writing final test predictions ...", flush=True)
        output_checks = _write_predictions(
            connection, prediction_output, arrays, raw_probability,
            final_probability, calibrator["selected_method"], batch_size,
        )
        print("[6/6] Freezing the final test audit ...", flush=True)
    finally:
        connection.close()

    invariants = {
        **upstream_checks,
        "reserved_test_row_count_unchanged": output_checks["rows"] == expected_test_rows,
        "one_prediction_per_test_snapshot": (
            output_checks["rows"] == output_checks["unique_snapshot_ids"]
        ),
        "final_probabilities_are_finite_and_bounded": (
            np.isfinite(final_probability).all()
            and np.all((final_probability >= 0) & (final_probability <= 1))
        ),
        "feature_order_matches_saved_model": True,
        "no_training_or_model_selection_performed": True,
    }
    report = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "status": "PASS" if all(invariants.values()) else "FAIL",
        "quality_status": "ALERT" if quality_alerts["any_alert_triggered"] else "STABLE",
        "runtime": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "numpy": np.__version__,
            "lightgbm": lightgbm.__version__,
            "platform": platform.platform(),
        },
        "settings": {
            "evaluation_policy": "single final evaluation on untouched test period",
            "selected_calibration_method": calibrator["selected_method"],
            "best_iteration": best_iteration,
            "minimum_segment_positives": min_segment_positives,
            "minimum_segment_negatives": min_segment_negatives,
            "chronological_time_slices": time_slices,
            "batch_size": batch_size,
            "memory_limit": memory_limit.upper(),
            "threads": threads,
        },
        "inputs": {
            "features": str(feature_path),
            "stage_assignments": str(stage_assignment_path),
            "tree_model": str(tree_model_path),
            "tree_model_sha256": model_sha256,
            "calibrator": str(calibrator_path),
            "module8_report": str(module8_report_path),
            "module9_report": str(module9_report_path),
        },
        "outputs": {"test_predictions": str(prediction_output)},
        "source_checks": source_checks,
        "overall_results": {
            "final_model": final_metrics,
            "raw_lightgbm": raw_metrics,
            "test_prevalence_constant": constant_metrics,
        },
        "quality_alerts": quality_alerts,
        "segment_results": segments,
        "chronological_stability": time_results,
        "prediction_performance": {
            "rows": len(final_probability),
            "prediction_seconds": prediction_seconds,
            "rows_per_second": len(final_probability) / prediction_seconds,
            "scope_note": "offline batch scoring; not an online service latency benchmark",
        },
        "prediction_output_checks": output_checks,
        "test_policy": {
            "test_opened_for_final_evaluation": True,
            "future_tuning_on_test_forbidden": True,
            "quality_alerts_are_diagnostic_only": True,
        },
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
    }
    if not report["all_invariants_passed"]:
        raise FinalTestError(
            "Module 10 invariants failed: " + json.dumps(invariants, ensure_ascii=False)
        )
    return _json_safe(report)


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    metrics = report["overall_results"]["final_model"]
    constant = report["overall_results"]["test_prevalence_constant"]
    alert_rows = "\n".join(
        f"| `{name}` | {'触发' if triggered else '未触发'} |"
        for name, triggered in report["quality_alerts"]["alerts"].items()
    )
    segment_rows: list[str] = []
    for group, rows in report["segment_results"].items():
        for row in rows:
            row_metrics = row["metrics"]
            segment_rows.append(
                "| {group} | {segment} | {rows} | {rate} | {auc} | {ap} | {loss} |".format(
                    group=group,
                    segment=row["segment"],
                    rows=_fmt(row["rows"]),
                    rate=(f"{row['prevalence']:.4%}" if row["prevalence"] is not None else "—"),
                    auc=_fmt(row_metrics["roc_auc"]) if row_metrics else "样本不足",
                    ap=_fmt(row_metrics["average_precision"]) if row_metrics else "样本不足",
                    loss=_fmt(row_metrics["log_loss"]) if row_metrics else "样本不足",
                )
            )
    time_rows = "\n".join(
        "| {name} | {rows} | {rate} | {auc} | {ap} | {loss} |".format(
            name=row["segment"], rows=_fmt(row["rows"]),
            rate=f"{row['prevalence']:.4%}",
            auc=_fmt(row["metrics"]["roc_auc"]) if row["metrics"] else "样本不足",
            ap=_fmt(row["metrics"]["average_precision"]) if row["metrics"] else "样本不足",
            loss=_fmt(row["metrics"]["log_loss"]) if row["metrics"] else "样本不足",
        )
        for row in report["chronological_stability"]
    )
    return f"""# 模块 10：最终测试集评价报告

工程状态：**{report['status']}**  
质量观察：**{report['quality_status']}**  
最终校准方法：**{report['settings']['selected_calibration_method']}**

## 1. 最终整体结果

| 指标 | 最终模型 | 测试购买率常数基线 |
| --- | ---: | ---: |
| 测试样本 | {_fmt(metrics['rows'])} | {_fmt(constant['rows'])} |
| 正例 | {_fmt(metrics['positives'])} | {_fmt(constant['positives'])} |
| 购买率 | {metrics['prevalence']:.4%} | {constant['prevalence']:.4%} |
| 平均预测概率 | {metrics['mean_predicted_probability']:.4%} | {constant['mean_predicted_probability']:.4%} |
| ROC-AUC | {_fmt(metrics['roc_auc'])} | {_fmt(constant['roc_auc'])} |
| Average Precision | {_fmt(metrics['average_precision'])} | {_fmt(constant['average_precision'])} |
| Log Loss | {_fmt(metrics['log_loss'])} | {_fmt(constant['log_loss'])} |
| Brier Score | {_fmt(metrics['brier_score'])} | {_fmt(constant['brier_score'])} |
| ECE | {_fmt(metrics['expected_calibration_error_10_equal_frequency_bins'])} | {_fmt(constant['expected_calibration_error_10_equal_frequency_bins'])} |

## 2. 预先固定的质量提示

| 提示 | 结果 |
| --- | --- |
{alert_rows}

提示用于解释时间外表现，不允许据此重新选择模型或校准器。

## 3. 场景分组

| 分组 | 场景 | 样本 | 购买率 | ROC-AUC | AP | Log Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(segment_rows)}

分组正例或负例少于预先规定的数量时，只报告规模和购买率。

## 4. 时间稳定性

| 时间片 | 样本 | 购买率 | ROC-AUC | AP | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
{time_rows}

## 5. 测试集纪律

测试集已经完成第一次正式开启。此后可复现同一评价，但不得使用测试结果继续调参、换模型或重新选择校准方法。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module10_final_test_report.json"
    markdown_path = report_dir / "module10_final_test_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/snapshot_features.parquet"))
    parser.add_argument("--stage-assignments", type=Path, default=Path("data/processed/snapshot_model_stage_assignments.parquet"))
    parser.add_argument("--tree-model", type=Path, default=Path("models/lightgbm_raw.txt"))
    parser.add_argument("--calibrator", type=Path, default=Path("models/probability_calibrator.joblib"))
    parser.add_argument("--module8-report", type=Path, default=Path("outputs/module8_tree_report.json"))
    parser.add_argument("--module9-report", type=Path, default=Path("outputs/module9_calibration_report.json"))
    parser.add_argument("--prediction-output", type=Path, default=Path("data/processed/test_final_predictions.parquet"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--min-segment-positives", type=int, default=DEFAULT_MIN_SEGMENT_POSITIVES)
    parser.add_argument("--min-segment-negatives", type=int, default=DEFAULT_MIN_SEGMENT_NEGATIVES)
    parser.add_argument("--time-slices", type=int, default=DEFAULT_TIME_SLICES)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = evaluate_final_test(
            args.features, args.stage_assignments, args.tree_model, args.calibrator,
            args.module8_report, args.module9_report, args.prediction_output,
            batch_size=args.batch_size,
            min_segment_positives=args.min_segment_positives,
            min_segment_negatives=args.min_segment_negatives,
            time_slices=args.time_slices,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (
        FinalTestError, FileNotFoundError, FileExistsError, ValueError,
        json.JSONDecodeError, duckdb.Error,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    metrics = report["overall_results"]["final_model"]
    print(f"Status: {report['status']}")
    print(f"Quality status: {report['quality_status']}")
    print(f"Test ROC-AUC: {metrics['roc_auc']:.6f}")
    print(f"Test AP: {metrics['average_precision']:.6f}")
    print(f"Test log loss: {metrics['log_loss']:.6f}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
