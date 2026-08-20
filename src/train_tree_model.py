"""Train and select the module 8 leakage-safe LightGBM model.

The module splits the existing chronological validation period into an earlier
tuning period and a later calibration period, with a 15-minute purge between
them. Candidate trees are selected on tuning data only. The selected structure
is then refit on train + tuning and produces raw probabilities for calibration.
The test split is never loaded into a feature matrix or scored here.
"""

from __future__ import annotations

import argparse
import gc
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

try:
    from .build_behavior_features import IDENTIFIER_COLUMNS
    from .build_item_features import BEHAVIOR_FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS
    from .build_time_splits import ASSIGNMENT_COLUMNS, MAIN_HORIZON_MS
    from .train_baseline import (
        TRANSFORMED_FEATURE_NAMES,
        _transformed_select_sql,
        evaluate_probabilities,
    )
except ImportError:
    from build_behavior_features import IDENTIFIER_COLUMNS
    from build_item_features import BEHAVIOR_FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS
    from build_time_splits import ASSIGNMENT_COLUMNS, MAIN_HORIZON_MS
    from train_baseline import (
        TRANSFORMED_FEATURE_NAMES,
        _transformed_select_sql,
        evaluate_probabilities,
    )


RAW_FEATURE_COLUMNS = BEHAVIOR_FEATURE_COLUMNS + ITEM_FEATURE_COLUMNS
EXPECTED_FEATURE_COLUMNS = IDENTIFIER_COLUMNS + RAW_FEATURE_COLUMNS
STAGE_ASSIGNMENT_COLUMNS = [
    "snapshot_id",
    "timestamp_ms",
    "split",
    "target_purchase_15m",
]
MODEL_STAGE_SPLITS = ("train", "tuning", "calibration", "test")
CATEGORICAL_FEATURE_COLUMNS = [
    "event_hour_utc",
    "event_day_of_week_utc",
    "item_category_id",
    "item_parent_category_id",
    "item_root_category_id",
]
DEFAULT_TUNING_FRACTION = 0.50
DEFAULT_CONFIG = {
    "max_rounds": 2000,
    "early_stopping_rounds": 100,
    "log_period": 50,
    "common_parameters": {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "feature_fraction": 0.90,
        "bagging_fraction": 0.90,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "max_bin": 255,
        "feature_pre_filter": False,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    },
    "candidates": [
        {
            "name": "conservative_31_leaves",
            "num_leaves": 31,
            "min_data_in_leaf": 2000,
        },
        {
            "name": "balanced_63_leaves",
            "num_leaves": 63,
            "min_data_in_leaf": 1000,
        },
        {
            "name": "flexible_127_leaves",
            "num_leaves": 127,
            "min_data_in_leaf": 500,
        },
    ],
}


class TreeTrainingError(RuntimeError):
    """Raised when module 8 cannot train without leakage or invalid data."""


def _sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _fetch_one_dict(connection: duckdb.DuckDBPyConnection, query: str) -> dict[str, Any]:
    cursor = connection.execute(query)
    row = cursor.fetchone()
    if row is None:
        return {}
    columns = [item[0] for item in cursor.description]
    return dict(zip(columns, row, strict=True))


def _fetch_all_dicts(
    connection: duckdb.DuckDBPyConnection, query: str
) -> list[dict[str, Any]]:
    cursor = connection.execute(query)
    columns = [item[0] for item in cursor.description]
    return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]


def _columns(connection: duckdb.DuckDBPyConnection, relation: str) -> list[str]:
    return [row[0] for row in connection.execute(f"DESCRIBE {relation}").fetchall()]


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


def load_training_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        raw = json.loads(json.dumps(DEFAULT_CONFIG))
    else:
        if not path.is_file():
            raise FileNotFoundError(f"Missing module 8 config: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "max_rounds",
        "early_stopping_rounds",
        "log_period",
        "common_parameters",
        "candidates",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"Module 8 config is missing keys: {missing}")
    if int(raw["max_rounds"]) < 1:
        raise ValueError("max_rounds must be at least 1.")
    if int(raw["early_stopping_rounds"]) < 1:
        raise ValueError("early_stopping_rounds must be at least 1.")
    if int(raw["log_period"]) < 0:
        raise ValueError("log_period cannot be negative.")
    if not isinstance(raw["common_parameters"], dict):
        raise ValueError("common_parameters must be a JSON object.")
    candidates = raw["candidates"]
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates must be a non-empty JSON list.")
    names: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate must be a JSON object.")
        candidate_missing = {"name", "num_leaves", "min_data_in_leaf"} - set(candidate)
        if candidate_missing:
            raise ValueError(
                f"Candidate is missing keys: {sorted(candidate_missing)}"
            )
        name = str(candidate["name"])
        if not name or name in names:
            raise ValueError("Candidate names must be non-empty and unique.")
        names.add(name)
        if int(candidate["num_leaves"]) < 2:
            raise ValueError("num_leaves must be at least 2.")
        if int(candidate["min_data_in_leaf"]) < 1:
            raise ValueError("min_data_in_leaf must be at least 1.")
    return raw


def _validate_sources(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    feature_columns = _columns(connection, "snapshot_features")
    if feature_columns != EXPECTED_FEATURE_COLUMNS:
        raise TreeTrainingError(
            "Module 5 feature schema does not match its whitelist. "
            f"Expected {EXPECTED_FEATURE_COLUMNS}, got {feature_columns}."
        )
    assignment_columns = _columns(connection, "split_assignments")
    if assignment_columns != ASSIGNMENT_COLUMNS:
        raise TreeTrainingError(
            "Module 6 assignment schema does not match its whitelist. "
            f"Expected {ASSIGNMENT_COLUMNS}, got {assignment_columns}."
        )

    feature_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS feature_rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_feature_snapshot_ids
        FROM snapshot_features
        """,
    )
    assignment_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS assignment_rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_assignment_snapshot_ids,
            COUNT(*) FILTER (WHERE target_purchase_15m IS NULL)::BIGINT
                AS null_targets,
            COUNT(*) FILTER (WHERE target_purchase_15m NOT IN (0, 1))::BIGINT
                AS invalid_targets,
            COUNT(*) FILTER (WHERE split = 'train')::BIGINT AS train_rows,
            COUNT(*) FILTER (WHERE split = 'validation')::BIGINT AS validation_rows,
            COUNT(*) FILTER (WHERE split = 'test')::BIGINT AS test_rows,
            COUNT(*) FILTER (
                WHERE split NOT IN ('train', 'validation', 'test')
            )::BIGINT AS invalid_splits
        FROM split_assignments
        """,
    )
    alignment_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*) FILTER (WHERE features.snapshot_id IS NULL)::BIGINT
                AS assignments_without_features,
            COUNT(*) FILTER (
                WHERE features.snapshot_id IS NOT NULL
                  AND assignments.timestamp_ms IS DISTINCT FROM features.timestamp_ms
            )::BIGINT AS timestamp_mismatches
        FROM split_assignments AS assignments
        LEFT JOIN snapshot_features AS features USING (snapshot_id)
        """,
    )
    invalid = {
        "duplicate_feature_snapshot_ids": (
            feature_checks["feature_rows"]
            - feature_checks["unique_feature_snapshot_ids"]
        ),
        "duplicate_assignment_snapshot_ids": (
            assignment_checks["assignment_rows"]
            - assignment_checks["unique_assignment_snapshot_ids"]
        ),
        "null_targets": assignment_checks["null_targets"],
        "invalid_targets": assignment_checks["invalid_targets"],
        "invalid_splits": assignment_checks["invalid_splits"],
        **alignment_checks,
    }
    for split in ("train", "validation", "test"):
        if assignment_checks[f"{split}_rows"] == 0:
            invalid[f"missing_{split}_rows"] = True
    invalid = {key: value for key, value in invalid.items() if value}
    if invalid:
        raise TreeTrainingError(
            "Module 5 and module 6 inputs failed validation: "
            + json.dumps(invalid, ensure_ascii=False)
        )
    return {
        "feature_checks": feature_checks,
        "assignment_checks": assignment_checks,
        "alignment_checks": alignment_checks,
    }


def _create_stage_assignments(
    connection: duckdb.DuckDBPyConnection,
    tuning_fraction: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not 0 < tuning_fraction < 1:
        raise ValueError("tuning_fraction must be between 0 and 1.")
    boundary = _fetch_one_dict(
        connection,
        f"""
        SELECT
            QUANTILE_DISC(timestamp_ms, {tuning_fraction:.12f})::BIGINT
                AS calibration_start_timestamp_ms,
            MIN(timestamp_ms)::BIGINT AS validation_start_timestamp_ms,
            MAX(timestamp_ms)::BIGINT AS validation_end_timestamp_ms
        FROM split_assignments
        WHERE split = 'validation'
        """,
    )
    calibration_start_ms = boundary["calibration_start_timestamp_ms"]
    validation_start_ms = boundary["validation_start_timestamp_ms"]
    validation_end_ms = boundary["validation_end_timestamp_ms"]
    if calibration_start_ms is None:
        raise TreeTrainingError("The validation split is empty.")
    purge_start_ms = calibration_start_ms - MAIN_HORIZON_MS
    if not validation_start_ms < purge_start_ms < calibration_start_ms <= validation_end_ms:
        raise TreeTrainingError(
            "The validation period is too short to create tuning, purge, and "
            "calibration periods."
        )

    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE stage_assignment_work AS
        SELECT
            snapshot_id,
            timestamp_ms,
            CASE
                WHEN split <> 'validation' THEN split
                WHEN timestamp_ms < {purge_start_ms} THEN 'tuning'
                WHEN timestamp_ms < {calibration_start_ms}
                    THEN 'purged_tuning_calibration'
                ELSE 'calibration'
            END AS partition_status,
            target_purchase_15m
        FROM split_assignments
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE model_stage_assignments AS
        SELECT
            snapshot_id,
            timestamp_ms,
            partition_status AS split,
            target_purchase_15m
        FROM stage_assignment_work
        WHERE partition_status IN ('train', 'tuning', 'calibration', 'test')
        ORDER BY snapshot_id
        """
    )
    statistics = _fetch_all_dicts(
        connection,
        """
        SELECT
            split,
            COUNT(*)::BIGINT AS rows,
            COUNT(*) FILTER (WHERE target_purchase_15m = 1)::BIGINT AS positives,
            COUNT(*) FILTER (WHERE target_purchase_15m = 0)::BIGINT AS negatives,
            AVG(target_purchase_15m)::DOUBLE AS positive_rate,
            MIN(timestamp_ms)::BIGINT AS start_timestamp_ms,
            MAX(timestamp_ms)::BIGINT AS end_timestamp_ms
        FROM model_stage_assignments
        GROUP BY split
        ORDER BY CASE split
            WHEN 'train' THEN 1 WHEN 'tuning' THEN 2
            WHEN 'calibration' THEN 3 ELSE 4 END
        """,
    )
    purged = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*) FILTER (
                WHERE partition_status = 'purged_tuning_calibration'
            )::BIGINT AS purged_rows,
            COUNT(*) FILTER (
                WHERE partition_status = 'purged_tuning_calibration'
                  AND target_purchase_15m = 1
            )::BIGINT AS purged_positives
        FROM stage_assignment_work
        """,
    )
    violations = _fetch_one_dict(
        connection,
        f"""
        SELECT
            COUNT(*) FILTER (
                WHERE split = 'tuning'
                  AND timestamp_ms + {MAIN_HORIZON_MS} >= {calibration_start_ms}
            )::BIGINT AS tuning_targets_touching_calibration,
            COUNT(*) FILTER (
                WHERE split = 'calibration'
                  AND timestamp_ms < {calibration_start_ms}
            )::BIGINT AS calibration_rows_before_boundary
        FROM model_stage_assignments
        """,
    )
    summary = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS modeling_rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
            COUNT(*) FILTER (WHERE target_purchase_15m IS NULL)::BIGINT
                AS null_targets,
            COUNT(*) FILTER (
                WHERE split NOT IN ('train', 'tuning', 'calibration', 'test')
            )::BIGINT AS invalid_splits
        FROM model_stage_assignments
        """,
    )
    class_map = {row["split"]: row for row in statistics}
    each_stage_has_both_classes = all(
        class_map.get(split, {}).get("positives", 0) > 0
        and class_map.get(split, {}).get("negatives", 0) > 0
        for split in MODEL_STAGE_SPLITS
    )
    original = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*) FILTER (WHERE split = 'validation')::BIGINT
                AS original_validation_rows,
            COUNT(*) FILTER (WHERE split = 'train')::BIGINT AS original_train_rows,
            COUNT(*) FILTER (WHERE split = 'test')::BIGINT AS original_test_rows
        FROM split_assignments
        """,
    )
    invariants = {
        "stage_schema_matches_whitelist": (
            _columns(connection, "model_stage_assignments")
            == STAGE_ASSIGNMENT_COLUMNS
        ),
        "one_assignment_per_retained_snapshot": (
            summary["modeling_rows"] == summary["unique_snapshot_ids"]
        ),
        "all_targets_are_nonnull": summary["null_targets"] == 0,
        "stage_names_are_valid": summary["invalid_splits"] == 0,
        "all_four_model_stages_exist_with_both_classes": each_stage_has_both_classes,
        "validation_rows_are_tuning_calibration_or_purged": (
            class_map["tuning"]["rows"]
            + class_map["calibration"]["rows"]
            + purged["purged_rows"]
            == original["original_validation_rows"]
        ),
        "original_train_rows_are_unchanged": (
            class_map["train"]["rows"] == original["original_train_rows"]
        ),
        "original_test_rows_are_unchanged": (
            class_map["test"]["rows"] == original["original_test_rows"]
        ),
        "tuning_target_windows_end_before_calibration": (
            violations["tuning_targets_touching_calibration"] == 0
        ),
        "calibration_timestamps_follow_boundary": (
            violations["calibration_rows_before_boundary"] == 0
        ),
    }
    audit = {
        "statistics": statistics,
        "purged": purged,
        "violations": violations,
        "summary": summary,
        "original_split_counts": original,
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
    }
    boundary.update(
        {
            "purge_start_timestamp_ms": purge_start_ms,
            "calibration_start_time_utc": datetime.fromtimestamp(
                calibration_start_ms / 1000, tz=UTC
            ),
            "purge_start_time_utc": datetime.fromtimestamp(
                purge_start_ms / 1000, tz=UTC
            ),
            "boundary_source": "validation timestamp quantile",
        }
    )
    if not audit["all_invariants_passed"]:
        raise TreeTrainingError(
            "Module 8 validation sub-split invariants failed: "
            + json.dumps(invariants, ensure_ascii=False)
        )
    return boundary, audit


def _atomic_copy_stage_assignments(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
    expected_rows: int,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-", suffix=".parquet", dir=output_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(name)
    temporary_path.unlink()
    try:
        connection.execute(
            f"""
            COPY (
                SELECT * FROM model_stage_assignments ORDER BY snapshot_id
            ) TO {_sql_string(temporary_path.as_posix())}
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        checks = _fetch_one_dict(
            connection,
            f"""
            SELECT
                COUNT(*)::BIGINT AS rows,
                COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids
            FROM read_parquet({_sql_string(temporary_path.as_posix())})
            """,
        )
        if checks["rows"] != expected_rows or checks["unique_snapshot_ids"] != expected_rows:
            raise TreeTrainingError(
                "Written model-stage assignments failed validation: "
                + json.dumps(checks, ensure_ascii=False)
            )
        os.replace(temporary_path, output_path)
        return checks
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _raw_feature_select_sql() -> str:
    return ", ".join(
        f"CAST(features.{column} AS DOUBLE) AS {column}"
        for column in RAW_FEATURE_COLUMNS
    )


def _load_split_matrix(
    connection: duckdb.DuckDBPyConnection,
    split: str,
    expected_rows: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if split not in ("train", "tuning", "calibration"):
        raise ValueError("Only train, tuning, and calibration matrices may be loaded.")
    feature_matrix = np.empty(
        (expected_rows, len(RAW_FEATURE_COLUMNS)), dtype=np.float32
    )
    targets = np.empty(expected_rows, dtype=np.uint8)
    snapshot_ids = np.empty(expected_rows, dtype=np.int64)
    timestamps = np.empty(expected_rows, dtype=np.int64)
    cursor = connection.execute(
        f"""
        SELECT
            assignments.snapshot_id,
            assignments.timestamp_ms,
            {_raw_feature_select_sql()},
            assignments.target_purchase_15m
        FROM model_stage_assignments AS assignments
        JOIN snapshot_features AS features USING (snapshot_id)
        WHERE assignments.split = {_sql_string(split)}
        ORDER BY assignments.snapshot_id
        """
    )
    offset = 0
    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break
        array = np.asarray(rows, dtype=np.float64)
        end = offset + len(array)
        if end > expected_rows:
            raise TreeTrainingError(f"Loaded too many rows for {split}.")
        snapshot_ids[offset:end] = array[:, 0].astype(np.int64)
        timestamps[offset:end] = array[:, 1].astype(np.int64)
        feature_matrix[offset:end] = array[:, 2:-1].astype(np.float32)
        targets[offset:end] = array[:, -1].astype(np.uint8)
        offset = end
    if offset != expected_rows:
        raise TreeTrainingError(
            f"Expected {expected_rows} {split} rows, loaded {offset}."
        )
    if np.isinf(feature_matrix).any():
        raise TreeTrainingError(f"Infinite feature values found in {split}.")
    if np.any((targets != 0) & (targets != 1)):
        raise TreeTrainingError(f"Invalid target values found in {split}.")
    return feature_matrix, targets, snapshot_ids, timestamps


def _load_baseline_bundle(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing module 7 baseline model: {path}")
    bundle = joblib.load(path)
    required = {
        "classifier",
        "scaler",
        "transformed_feature_names",
        "train_prevalence",
    }
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise TreeTrainingError("Module 7 baseline model bundle is incomplete.")
    if list(bundle["transformed_feature_names"]) != TRANSFORMED_FEATURE_NAMES:
        raise TreeTrainingError(
            "Module 7 baseline transformed feature schema does not match module 8."
        )
    prevalence = float(bundle["train_prevalence"])
    if not 0 < prevalence < 1:
        raise TreeTrainingError("Module 7 train prevalence is invalid.")
    return bundle


def _score_baseline_on_stage(
    connection: duckdb.DuckDBPyConnection,
    split: str,
    expected_rows: int,
    batch_size: int,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    cursor = connection.execute(
        f"""
        SELECT
            {_transformed_select_sql()},
            assignments.target_purchase_15m
        FROM model_stage_assignments AS assignments
        JOIN snapshot_features AS features USING (snapshot_id)
        WHERE assignments.split = {_sql_string(split)}
        ORDER BY assignments.snapshot_id
        """
    )
    target_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    total_rows = 0
    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break
        array = np.asarray(rows, dtype=np.float64)
        features = array[:, :-1]
        targets = array[:, -1].astype(np.uint8)
        if not np.isfinite(features).all():
            raise TreeTrainingError(
                f"Non-finite baseline-transformed values found in {split}."
            )
        transformed = bundle["scaler"].transform(features)
        probabilities = bundle["classifier"].predict_proba(transformed)[:, 1]
        target_parts.append(targets)
        probability_parts.append(probabilities)
        total_rows += len(targets)
    if total_rows != expected_rows:
        raise TreeTrainingError(
            f"Expected {expected_rows} baseline {split} rows, scored {total_rows}."
        )
    return np.concatenate(target_parts), np.concatenate(probability_parts)


def _quality_gates(
    tree_metrics: dict[str, Any],
    constant_metrics: dict[str, Any],
    logistic_metrics: dict[str, Any],
) -> dict[str, bool]:
    tree_top = tree_metrics["top_fraction_metrics"]
    logistic_top = logistic_metrics["top_fraction_metrics"]
    return {
        "average_precision_exceeds_logistic": (
            tree_metrics["average_precision"] > logistic_metrics["average_precision"]
        ),
        "roc_auc_exceeds_logistic": (
            tree_metrics["roc_auc"] > logistic_metrics["roc_auc"]
        ),
        "top_1pct_lift_at_least_logistic": (
            tree_top["top_1pct"]["lift"] >= logistic_top["top_1pct"]["lift"]
        ),
        "top_5pct_lift_at_least_logistic": (
            tree_top["top_5pct"]["lift"] >= logistic_top["top_5pct"]["lift"]
        ),
        "log_loss_beats_constant": (
            tree_metrics["log_loss"] < constant_metrics["log_loss"]
        ),
        "brier_score_beats_constant": (
            tree_metrics["brier_score"] < constant_metrics["brier_score"]
        ),
    }


def _candidate_parameters(
    config: dict[str, Any], candidate: dict[str, Any], random_seed: int, threads: int
) -> dict[str, Any]:
    params = dict(config["common_parameters"])
    params.update({key: value for key, value in candidate.items() if key != "name"})
    params.update(
        {
            "seed": random_seed,
            "feature_fraction_seed": random_seed,
            "bagging_seed": random_seed,
            "data_random_seed": random_seed,
            "num_threads": threads,
        }
    )
    return params


def _train_candidates(
    lightgbm: Any,
    train_features: np.ndarray,
    train_target: np.ndarray,
    tuning_features: np.ndarray,
    tuning_target: np.ndarray,
    config: dict[str, Any],
    baseline_metrics: dict[str, dict[str, Any]],
    random_seed: int,
    threads: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    train_dataset = lightgbm.Dataset(
        train_features,
        label=train_target,
        feature_name=RAW_FEATURE_COLUMNS,
        categorical_feature=CATEGORICAL_FEATURE_COLUMNS,
        free_raw_data=False,
    )
    tuning_dataset = lightgbm.Dataset(
        tuning_features,
        label=tuning_target,
        feature_name=RAW_FEATURE_COLUMNS,
        categorical_feature=CATEGORICAL_FEATURE_COLUMNS,
        reference=train_dataset,
        free_raw_data=False,
    )
    results: list[dict[str, Any]] = []
    for candidate in config["candidates"]:
        params = _candidate_parameters(config, candidate, random_seed, threads)
        print(f"      training {candidate['name']} ...", flush=True)
        booster = lightgbm.train(
            params,
            train_dataset,
            num_boost_round=int(config["max_rounds"]),
            valid_sets=[tuning_dataset],
            valid_names=["tuning"],
            callbacks=[
                lightgbm.early_stopping(
                    int(config["early_stopping_rounds"]), verbose=False
                ),
                lightgbm.log_evaluation(period=int(config["log_period"])),
            ],
        )
        best_iteration = int(booster.best_iteration or config["max_rounds"])
        probability = booster.predict(tuning_features, num_iteration=best_iteration)
        metrics = evaluate_probabilities(tuning_target, probability)
        gates = _quality_gates(
            metrics,
            baseline_metrics["constant_train_prevalence"],
            baseline_metrics["logistic"],
        )
        results.append(
            {
                "name": candidate["name"],
                "parameters": params,
                "best_iteration": best_iteration,
                "metrics": metrics,
                "quality_gates": gates,
                "all_quality_gates_passed": all(gates.values()),
            }
        )
        print(
            f"      {candidate['name']}: iteration={best_iteration}, "
            f"log_loss={metrics['log_loss']:.6f}, "
            f"AP={metrics['average_precision']:.6f}",
            flush=True,
        )
        del booster, probability
        gc.collect()
    passing = [row for row in results if row["all_quality_gates_passed"]]
    selection_pool = passing if passing else results
    selected = min(
        selection_pool,
        key=lambda row: (row["metrics"]["log_loss"], -row["metrics"]["average_precision"]),
    )
    return selected, results


def _write_booster(booster: Any, output_path: Path, best_iteration: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-", suffix=output_path.suffix, dir=output_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(name)
    temporary_path.unlink()
    try:
        booster.save_model(str(temporary_path), num_iteration=best_iteration)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_calibration_predictions(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
    snapshot_ids: np.ndarray,
    timestamps: np.ndarray,
    targets: np.ndarray,
    probabilities: np.ndarray,
    batch_size: int,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE calibration_prediction_work (
            snapshot_id BIGINT,
            timestamp_ms BIGINT,
            split VARCHAR,
            target_purchase_15m UTINYINT,
            raw_probability DOUBLE
        )
        """
    )
    for start in range(0, len(targets), batch_size):
        end = min(start + batch_size, len(targets))
        rows = list(
            zip(
                snapshot_ids[start:end].tolist(),
                timestamps[start:end].tolist(),
                ["calibration"] * (end - start),
                targets[start:end].tolist(),
                probabilities[start:end].tolist(),
                strict=True,
            )
        )
        connection.executemany(
            "INSERT INTO calibration_prediction_work VALUES (?, ?, ?, ?, ?)", rows
        )
    descriptor, name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-", suffix=".parquet", dir=output_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(name)
    temporary_path.unlink()
    try:
        connection.execute(
            f"""
            COPY (
                SELECT * FROM calibration_prediction_work ORDER BY snapshot_id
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
                    WHERE raw_probability IS NULL
                       OR NOT isfinite(raw_probability)
                       OR raw_probability < 0 OR raw_probability > 1
                )::BIGINT AS invalid_probabilities,
                COUNT(*) FILTER (WHERE split <> 'calibration')::BIGINT
                    AS non_calibration_rows
            FROM read_parquet({_sql_string(temporary_path.as_posix())})
            """,
        )
        if (
            checks["rows"] != len(targets)
            or checks["unique_snapshot_ids"] != len(targets)
            or checks["invalid_probabilities"]
            or checks["non_calibration_rows"]
        ):
            raise TreeTrainingError(
                "Written calibration predictions failed validation: "
                + json.dumps(checks, ensure_ascii=False)
            )
        os.replace(temporary_path, output_path)
        return checks
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _feature_importance(booster: Any) -> list[dict[str, Any]]:
    gain = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")
    total_gain = float(np.sum(gain))
    rows = [
        {
            "feature": feature,
            "gain": float(feature_gain),
            "gain_fraction": float(feature_gain / total_gain) if total_gain else 0.0,
            "split_count": int(split_count),
        }
        for feature, feature_gain, split_count in zip(
            RAW_FEATURE_COLUMNS, gain, splits, strict=True
        )
    ]
    return sorted(rows, key=lambda row: row["gain"], reverse=True)


def train_tree_model(
    feature_path: Path,
    assignment_path: Path,
    baseline_model_path: Path,
    stage_assignment_output: Path,
    model_output: Path,
    calibration_prediction_output: Path,
    *,
    training_config: dict[str, Any] | None = None,
    tuning_fraction: float = DEFAULT_TUNING_FRACTION,
    batch_size: int = 50_000,
    random_seed: int = 42,
    memory_limit: str = "4GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    try:
        import lightgbm
    except ImportError as exc:
        raise TreeTrainingError(
            "LightGBM is not installed. Run the requirements installation command first."
        ) from exc

    config = load_training_config(None) if training_config is None else training_config
    feature_path = feature_path.resolve()
    assignment_path = assignment_path.resolve()
    baseline_model_path = baseline_model_path.resolve()
    stage_assignment_output = stage_assignment_output.resolve()
    model_output = model_output.resolve()
    calibration_prediction_output = calibration_prediction_output.resolve()
    for path in (feature_path, assignment_path, baseline_model_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
    outputs = (stage_assignment_output, model_output, calibration_prediction_output)
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Module 8 output already exists. Use --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )
    if batch_size < 100:
        raise ValueError("batch_size must be at least 100.")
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

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"SET memory_limit = {_sql_string(memory_limit.upper())}")
        connection.execute(f"SET threads = {threads}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET temp_directory = {_sql_string(temp_dir.as_posix())}")
        connection.execute(
            f"CREATE TEMP VIEW snapshot_features AS SELECT * FROM "
            f"read_parquet({_sql_string(feature_path.as_posix())})"
        )
        connection.execute(
            f"CREATE TEMP VIEW split_assignments AS SELECT * FROM "
            f"read_parquet({_sql_string(assignment_path.as_posix())})"
        )

        print("[1/8] Validating module 5 features and module 6 splits ...", flush=True)
        source_checks = _validate_sources(connection)
        baseline_bundle = _load_baseline_bundle(baseline_model_path)

        print("[2/8] Splitting validation into tuning and calibration ...", flush=True)
        boundaries, stage_audit = _create_stage_assignments(
            connection, tuning_fraction
        )
        stage_output_checks = _atomic_copy_stage_assignments(
            connection,
            stage_assignment_output,
            stage_audit["summary"]["modeling_rows"],
        )
        stage_counts = {row["split"]: row for row in stage_audit["statistics"]}

        print("[3/8] Re-scoring module 7 baselines on the tuning period ...", flush=True)
        baseline_target, baseline_probability = _score_baseline_on_stage(
            connection,
            "tuning",
            stage_counts["tuning"]["rows"],
            batch_size,
            baseline_bundle,
        )
        constant_probability = np.full(
            len(baseline_target),
            float(baseline_bundle["train_prevalence"]),
            dtype=np.float64,
        )
        tuning_baselines = {
            "constant_train_prevalence": evaluate_probabilities(
                baseline_target, constant_probability
            ),
            "logistic": evaluate_probabilities(
                baseline_target, baseline_probability
            ),
        }
        del baseline_target, baseline_probability, constant_probability
        gc.collect()

        print("[4/8] Loading train and tuning matrices ...", flush=True)
        train_features, train_target, _, _ = _load_split_matrix(
            connection, "train", stage_counts["train"]["rows"], batch_size
        )
        tuning_features, tuning_target, _, _ = _load_split_matrix(
            connection, "tuning", stage_counts["tuning"]["rows"], batch_size
        )

        print("[5/8] Training and comparing LightGBM candidates ...", flush=True)
        selected, candidates = _train_candidates(
            lightgbm,
            train_features,
            train_target,
            tuning_features,
            tuning_target,
            config,
            tuning_baselines,
            random_seed,
            threads,
        )

        print("[6/8] Refitting the selected structure on train + tuning ...", flush=True)
        combined_features = np.concatenate((train_features, tuning_features), axis=0)
        combined_target = np.concatenate((train_target, tuning_target), axis=0)
        del train_features, train_target, tuning_features, tuning_target
        gc.collect()
        final_dataset = lightgbm.Dataset(
            combined_features,
            label=combined_target,
            feature_name=RAW_FEATURE_COLUMNS,
            categorical_feature=CATEGORICAL_FEATURE_COLUMNS,
            free_raw_data=False,
        )
        final_booster = lightgbm.train(
            selected["parameters"],
            final_dataset,
            num_boost_round=int(selected["best_iteration"]),
            callbacks=[lightgbm.log_evaluation(period=int(config["log_period"]))],
        )
        _write_booster(final_booster, model_output, int(selected["best_iteration"]))
        feature_importance = _feature_importance(final_booster)
        del combined_features, combined_target, final_dataset
        gc.collect()

        print("[7/8] Generating raw probabilities for calibration only ...", flush=True)
        (
            calibration_features,
            calibration_target,
            calibration_snapshot_ids,
            calibration_timestamps,
        ) = _load_split_matrix(
            connection,
            "calibration",
            stage_counts["calibration"]["rows"],
            batch_size,
        )
        calibration_probability = final_booster.predict(
            calibration_features, num_iteration=int(selected["best_iteration"])
        )
        calibration_metrics = evaluate_probabilities(
            calibration_target, calibration_probability
        )
        calibration_output_checks = _write_calibration_predictions(
            connection,
            calibration_prediction_output,
            calibration_snapshot_ids,
            calibration_timestamps,
            calibration_target,
            calibration_probability,
            batch_size,
        )
        del calibration_features
        gc.collect()

        print("[8/8] Auditing outputs and reserved test policy ...", flush=True)
    finally:
        connection.close()

    invariants = {
        "source_and_stage_invariants_passed": stage_audit["all_invariants_passed"],
        "stage_assignment_output_matches_retained_rows": (
            stage_output_checks["rows"] == stage_audit["summary"]["modeling_rows"]
        ),
        "selected_model_was_chosen_without_calibration_labels": True,
        "final_refit_uses_train_and_tuning_only": True,
        "calibration_predictions_cover_calibration_rows": (
            calibration_output_checks["rows"] == stage_counts["calibration"]["rows"]
        ),
        "calibration_probabilities_are_finite_and_bounded": (
            np.isfinite(calibration_probability).all()
            and np.all((calibration_probability >= 0) & (calibration_probability <= 1))
        ),
        "test_predictions_not_generated": True,
        "saved_model_exists": model_output.is_file(),
    }
    report = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "status": "PASS" if all(invariants.values()) else "FAIL",
        "runtime": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "numpy": np.__version__,
            "lightgbm": lightgbm.__version__,
            "platform": platform.platform(),
        },
        "settings": {
            "model_family": "LightGBM gradient-boosted decision trees",
            "objective": "unweighted binary log loss",
            "class_weight": None,
            "negative_downsampling": False,
            "tuning_fraction_within_validation": tuning_fraction,
            "selection_rule": (
                "lowest tuning log loss among candidates passing all quality gates; "
                "otherwise lowest tuning log loss with failure recorded"
            ),
            "random_seed": random_seed,
            "batch_size": batch_size,
            "memory_limit": memory_limit.upper(),
            "threads": threads,
            "training_config": config,
        },
        "inputs": {
            "features": str(feature_path),
            "split_assignments": str(assignment_path),
            "baseline_model": str(baseline_model_path),
        },
        "outputs": {
            "stage_assignments": str(stage_assignment_output),
            "model": str(model_output),
            "calibration_raw_predictions": str(calibration_prediction_output),
            "model_size_mb": round(model_output.stat().st_size / 1024**2, 3),
        },
        "source_checks": source_checks,
        "validation_subsplit": {
            "boundaries": boundaries,
            "audit": stage_audit,
            "output_checks": stage_output_checks,
        },
        "feature_policy": {
            "feature_count": len(RAW_FEATURE_COLUMNS),
            "feature_columns": RAW_FEATURE_COLUMNS,
            "categorical_features": CATEGORICAL_FEATURE_COLUMNS,
            "identifier_columns_excluded": IDENTIFIER_COLUMNS,
            "missing_values": "retained as NaN for LightGBM native handling",
        },
        "tuning_baselines": tuning_baselines,
        "candidate_results": candidates,
        "selection": {
            "selected_candidate": selected["name"],
            "selected_best_iteration": selected["best_iteration"],
            "selected_tuning_metrics": selected["metrics"],
            "selected_quality_gates": selected["quality_gates"],
            "all_quality_gates_passed": selected["all_quality_gates_passed"],
            "candidate_accepted_as_final_raw_model": selected[
                "all_quality_gates_passed"
            ],
        },
        "calibration_period_raw_results": calibration_metrics,
        "calibration_prediction_output_checks": calibration_output_checks,
        "feature_importance": feature_importance,
        "test_policy": {
            "test_rows_reserved": stage_counts["test"]["rows"],
            "test_predictions_generated": False,
            "reason": (
                "reserve test for one final evaluation after probability calibration "
                "and all model choices"
            ),
        },
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
    }
    if not report["all_invariants_passed"]:
        raise TreeTrainingError(
            "Module 8 invariants failed: "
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
    constant = report["tuning_baselines"]["constant_train_prevalence"]
    logistic = report["tuning_baselines"]["logistic"]
    selected = report["selection"]["selected_tuning_metrics"]
    calibration = report["calibration_period_raw_results"]
    stage_rows = "\n".join(
        "| {split} | {rows} | {positives} | {rate:.4%} |".format(
            split=row["split"],
            rows=_fmt(row["rows"]),
            positives=_fmt(row["positives"]),
            rate=row["positive_rate"],
        )
        for row in report["validation_subsplit"]["audit"]["statistics"]
    )
    candidate_rows = "\n".join(
        "| {name} | {iteration} | {loss:.6f} | {ap:.6f} | {auc:.6f} | {passed} |".format(
            name=row["name"],
            iteration=row["best_iteration"],
            loss=row["metrics"]["log_loss"],
            ap=row["metrics"]["average_precision"],
            auc=row["metrics"]["roc_auc"],
            passed="通过" if row["all_quality_gates_passed"] else "未通过",
        )
        for row in report["candidate_results"]
    )
    importance_rows = "\n".join(
        f"| `{row['feature']}` | {row['gain_fraction']:.2%} | {row['split_count']:,} |"
        for row in report["feature_importance"][:15]
    )
    invariant_rows = "\n".join(
        f"| `{name}` | {_fmt(passed)} |"
        for name, passed in report["invariants"].items()
    )
    return f"""# 模块 8：LightGBM非线性模型报告

状态：**{report['status']}**  
生成时间（UTC）：{report['generated_at_utc']}  
运行时间：{_fmt(report['elapsed_seconds'])} 秒

## 1. 验证阶段时间切分

| 阶段 | 快照数 | 正例数 | 正例率 |
| --- | ---: | ---: | ---: |
{stage_rows}

- 调参—校准边界：{report['validation_subsplit']['boundaries']['calibration_start_time_utc']}
- 边界清除：{_fmt(report['validation_subsplit']['audit']['purged']['purged_rows'])} 条
- 测试集仍保留：{_fmt(report['test_policy']['test_rows_reserved'])} 条

## 2. 调参段公平基线

| 模型 | ROC-AUC | Average Precision | Log Loss | Brier Score |
| --- | ---: | ---: | ---: | ---: |
| 训练集购买率常数 | {constant['roc_auc']:.6f} | {constant['average_precision']:.6f} | {constant['log_loss']:.6f} | {constant['brier_score']:.6f} |
| 模块7逻辑回归 | {logistic['roc_auc']:.6f} | {logistic['average_precision']:.6f} | {logistic['log_loss']:.6f} | {logistic['brier_score']:.6f} |

## 3. LightGBM候选模型

| 候选 | 最佳轮数 | Log Loss | AP | ROC-AUC | 质量门槛 |
| --- | ---: | ---: | ---: | ---: | --- |
{candidate_rows}

选中：`{report['selection']['selected_candidate']}`，最佳轮数为 {report['selection']['selected_best_iteration']}。  
全部质量门槛：**{'通过' if report['selection']['all_quality_gates_passed'] else '未通过'}**。

选中模型在调参段：AP={selected['average_precision']:.6f}，Log Loss={selected['log_loss']:.6f}。  
重训模型在校准段的原始概率：AP={calibration['average_precision']:.6f}，Log Loss={calibration['log_loss']:.6f}，ECE={calibration['expected_calibration_error_10_equal_frequency_bins']:.6f}。

校准段指标只用于描述固定模型的原始概率，不参与模块8的候选选择。模块9将在该段拟合概率校准器。

## 4. 特征重要性（Gain）

| 特征 | Gain占比 | 分裂次数 |
| --- | ---: | ---: |
{importance_rows}

特征重要性表示模型使用程度，不代表因果影响。

## 5. 工程不变量

| 检查 | 结果 |
| --- | --- |
{invariant_rows}

本模块没有生成任何测试集预测。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module8_tree_report.json"
    markdown_path = report_dir / "module8_tree_report.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/processed/snapshot_features.parquet"),
    )
    parser.add_argument(
        "--split-assignments",
        type=Path,
        default=Path("data/processed/snapshot_split_assignments.parquet"),
    )
    parser.add_argument(
        "--baseline-model",
        type=Path,
        default=Path("models/baseline_logistic.joblib"),
    )
    parser.add_argument(
        "--stage-assignments-output",
        type=Path,
        default=Path("data/processed/snapshot_model_stage_assignments.parquet"),
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/lightgbm_raw.txt"),
    )
    parser.add_argument(
        "--calibration-predictions-output",
        type=Path,
        default=Path("data/processed/calibration_raw_predictions.parquet"),
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/module8_lightgbm.json")
    )
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--tuning-fraction", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_training_config(args.config.resolve())
        report = train_tree_model(
            args.features,
            args.split_assignments,
            args.baseline_model,
            args.stage_assignments_output,
            args.model_output,
            args.calibration_predictions_output,
            training_config=config,
            tuning_fraction=args.tuning_fraction,
            batch_size=args.batch_size,
            random_seed=args.random_seed,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (
        TreeTrainingError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
        json.JSONDecodeError,
        duckdb.Error,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Status: {report['status']}")
    print(f"Selected model: {report['selection']['selected_candidate']}")
    print(
        "Quality gates: "
        + ("PASS" if report["selection"]["all_quality_gates_passed"] else "NOT PASSED")
    )
    print(f"Model: {report['outputs']['model']}")
    print(f"Calibration predictions: {report['outputs']['calibration_raw_predictions']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
