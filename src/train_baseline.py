"""Train and validate constant and incremental logistic baselines.

Run after modules 5 and 6:

    python src/train_baseline.py

Only train and validation predictions are used. The test split is reserved for
the final evaluation after model and calibration choices are fixed.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator

import duckdb
import joblib
import numpy as np
import sklearn
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

try:
    from .build_behavior_features import IDENTIFIER_COLUMNS
    from .build_item_features import (
        BEHAVIOR_FEATURE_COLUMNS,
        ITEM_FEATURE_COLUMNS,
    )
    from .build_time_splits import ASSIGNMENT_COLUMNS
except ImportError:
    from build_behavior_features import IDENTIFIER_COLUMNS
    from build_item_features import BEHAVIOR_FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS
    from build_time_splits import ASSIGNMENT_COLUMNS


RAW_FEATURE_COLUMNS = BEHAVIOR_FEATURE_COLUMNS + ITEM_FEATURE_COLUMNS
EXPECTED_FEATURE_COLUMNS = IDENTIFIER_COLUMNS + RAW_FEATURE_COLUMNS
EXCLUDED_CATEGORY_COLUMNS = [
    "item_category_id",
    "item_parent_category_id",
    "item_root_category_id",
]
CYCLIC_COLUMNS = ["event_hour_utc", "event_day_of_week_utc"]
RATE_COLUMNS = [
    "user_prior_purchase_rate",
    "user_item_prior_purchase_rate",
    "item_prior_purchase_rate",
]
BINARY_COLUMNS = [
    "current_event_is_addtocart",
    "is_user_first_seen",
    "is_user_item_first_seen",
    "is_item_first_seen",
    "session_has_prior_addtocart",
    "session_item_has_prior_addtocart",
    "user_item_was_purchased_before",
    "item_available",
    "is_category_missing",
    "is_category_hierarchy_missing",
    "is_availability_missing",
]
PASSTHROUGH_COLUMNS = ["item_category_depth"]
LOG1P_COLUMNS = [
    column
    for column in RAW_FEATURE_COLUMNS
    if column
    not in set(
        EXCLUDED_CATEGORY_COLUMNS
        + CYCLIC_COLUMNS
        + RATE_COLUMNS
        + BINARY_COLUMNS
        + PASSTHROUGH_COLUMNS
    )
]
TRANSFORMED_FEATURE_NAMES = (
    [f"log1p__{column}" for column in LOG1P_COLUMNS]
    + RATE_COLUMNS
    + BINARY_COLUMNS
    + PASSTHROUGH_COLUMNS
    + [
        "event_hour_sin",
        "event_hour_cos",
        "event_day_of_week_sin",
        "event_day_of_week_cos",
    ]
)
TOP_FRACTIONS = (0.01, 0.05, 0.10)


class BaselineTrainingError(RuntimeError):
    """Raised when baseline training or validation is unsafe."""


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


def _transformed_select_sql() -> str:
    expressions = [
        (
            f"LN(1.0 + COALESCE(CAST(features.{column} AS DOUBLE), 0.0)) "
            f"AS log1p__{column}"
        )
        for column in LOG1P_COLUMNS
    ]
    expressions.extend(
        f"COALESCE(CAST(features.{column} AS DOUBLE), 0.0) AS {column}"
        for column in RATE_COLUMNS + BINARY_COLUMNS + PASSTHROUGH_COLUMNS
    )
    expressions.extend(
        [
            "SIN(2.0 * PI() * features.event_hour_utc / 24.0) AS event_hour_sin",
            "COS(2.0 * PI() * features.event_hour_utc / 24.0) AS event_hour_cos",
            (
                "SIN(2.0 * PI() * features.event_day_of_week_utc / 7.0) "
                "AS event_day_of_week_sin"
            ),
            (
                "COS(2.0 * PI() * features.event_day_of_week_utc / 7.0) "
                "AS event_day_of_week_cos"
            ),
        ]
    )
    return ",\n            ".join(expressions)


def _validate_sources(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    feature_columns = _columns(connection, "snapshot_features")
    if feature_columns != EXPECTED_FEATURE_COLUMNS:
        raise BaselineTrainingError(
            "Module 5 feature schema does not match its whitelist. "
            f"Expected {EXPECTED_FEATURE_COLUMNS}, got {feature_columns}."
        )
    assignment_columns = _columns(connection, "split_assignments")
    if assignment_columns != ASSIGNMENT_COLUMNS:
        raise BaselineTrainingError(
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
            COUNT(*) FILTER (
                WHERE target_purchase_15m NOT IN (0, 1)
            )::BIGINT AS invalid_targets,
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
    class_checks = _fetch_all_dicts(
        connection,
        """
        SELECT
            split,
            COUNT(*)::BIGINT AS rows,
            COUNT(*) FILTER (WHERE target_purchase_15m = 1)::BIGINT AS positives,
            COUNT(*) FILTER (WHERE target_purchase_15m = 0)::BIGINT AS negatives
        FROM split_assignments
        WHERE split IN ('train', 'validation')
        GROUP BY split
        ORDER BY split
        """,
    )
    negative_expression = " + ".join(
        f"COUNT(*) FILTER (WHERE {column} < 0)" for column in LOG1P_COLUMNS
    )
    transform_checks = _fetch_one_dict(
        connection,
        f"""
        SELECT ({negative_expression})::BIGINT AS negative_log1p_inputs
        FROM snapshot_features AS features
        JOIN split_assignments AS assignments USING (snapshot_id)
        WHERE assignments.split IN ('train', 'validation')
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
        "negative_log1p_inputs": transform_checks["negative_log1p_inputs"],
        **alignment_checks,
    }
    invalid = {key: value for key, value in invalid.items() if value}
    class_map = {row["split"]: row for row in class_checks}
    for split in ("train", "validation"):
        row = class_map.get(split)
        if row is None or row["positives"] == 0 or row["negatives"] == 0:
            invalid[f"{split}_missing_class"] = True
    if assignment_checks["test_rows"] == 0:
        invalid["missing_reserved_test_rows"] = True
    if invalid:
        raise BaselineTrainingError(
            "Module 5 and module 6 inputs failed validation: "
            + json.dumps(invalid, ensure_ascii=False)
        )
    return {
        "feature_checks": feature_checks,
        "assignment_checks": assignment_checks,
        "alignment_checks": alignment_checks,
        "train_validation_class_checks": class_checks,
        "transform_checks": transform_checks,
    }


def _create_modeling_view(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW baseline_modeling_rows AS
        SELECT
            assignments.snapshot_id,
            assignments.split,
            {_transformed_select_sql()},
            CAST(assignments.target_purchase_15m AS UTINYINT)
                AS target_purchase_15m
        FROM split_assignments AS assignments
        JOIN snapshot_features AS features USING (snapshot_id)
        """
    )
    actual = _columns(connection, "baseline_modeling_rows")
    expected = [
        "snapshot_id",
        "split",
        *TRANSFORMED_FEATURE_NAMES,
        "target_purchase_15m",
    ]
    if actual != expected:
        raise BaselineTrainingError(
            f"Transformed feature schema mismatch. Expected {expected}, got {actual}."
        )


def _iter_batches(
    connection: duckdb.DuckDBPyConnection,
    split: str,
    batch_size: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if split not in ("train", "validation"):
        raise ValueError("Only train and validation batches may be requested.")
    selected = ", ".join(TRANSFORMED_FEATURE_NAMES)
    cursor = connection.execute(
        f"""
        SELECT {selected}, target_purchase_15m
        FROM baseline_modeling_rows
        WHERE split = {_sql_string(split)}
        ORDER BY snapshot_id
        """
    )
    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break
        array = np.asarray(rows, dtype=np.float64)
        features = array[:, :-1]
        target = array[:, -1].astype(np.uint8, copy=False)
        if not np.isfinite(features).all():
            raise BaselineTrainingError(
                f"Non-finite transformed values found in the {split} split."
            )
        yield features, target


def _collect_predictions(
    connection: duckdb.DuckDBPyConnection,
    split: str,
    batch_size: int,
    scaler: StandardScaler,
    classifier: SGDClassifier,
) -> tuple[np.ndarray, np.ndarray]:
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for features, target in _iter_batches(connection, split, batch_size):
        transformed = scaler.transform(features)
        probability = classifier.predict_proba(transformed)[:, 1]
        targets.append(target)
        probabilities.append(probability)
    if not targets:
        raise BaselineTrainingError(f"No rows found for split: {split}")
    return np.concatenate(targets), np.concatenate(probabilities)


def _calibration_bins(
    target: np.ndarray,
    probability: np.ndarray,
    n_bins: int = 10,
) -> tuple[list[dict[str, Any]], float]:
    quantile_edges = np.quantile(
        probability, np.linspace(0.0, 1.0, n_bins + 1)
    )
    unique_edges = np.unique(quantile_edges)
    if len(unique_edges) == 1:
        bin_assignments = np.zeros(len(probability), dtype=np.int16)
    else:
        bin_assignments = np.searchsorted(
            unique_edges[1:-1], probability, side="right"
        )
    bins: list[dict[str, Any]] = []
    weighted_error = 0.0
    for index in range(int(np.max(bin_assignments)) + 1):
        indices = np.flatnonzero(bin_assignments == index)
        if len(indices) == 0:
            continue
        mean_probability = float(np.mean(probability[indices]))
        observed_rate = float(np.mean(target[indices]))
        weighted_error += len(indices) * abs(mean_probability - observed_rate)
        bins.append(
            {
                "bin": index + 1,
                "count": len(indices),
                "min_probability": float(np.min(probability[indices])),
                "max_probability": float(np.max(probability[indices])),
                "mean_probability": mean_probability,
                "observed_rate": observed_rate,
            }
        )
    return bins, weighted_error / len(target)


def evaluate_probabilities(
    target: np.ndarray,
    probability: np.ndarray,
) -> dict[str, Any]:
    target = np.asarray(target, dtype=np.uint8)
    probability = np.asarray(probability, dtype=np.float64)
    if len(target) != len(probability) or len(target) == 0:
        raise ValueError("Targets and probabilities must have the same non-zero length.")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be finite and between 0 and 1.")
    prevalence = float(np.mean(target))
    bins, expected_calibration_error = _calibration_bins(target, probability)
    all_probabilities_tied = bool(np.all(probability == probability[0]))
    ranking_order = np.argsort(-probability, kind="stable")
    top_fraction_metrics: dict[str, dict[str, Any]] = {}
    for fraction in TOP_FRACTIONS:
        selected_count = max(1, int(math.ceil(len(target) * fraction)))
        if all_probabilities_tied:
            top_fraction_metrics[f"top_{int(fraction * 100)}pct"] = {
                "selected_rows": selected_count,
                "selected_positives": None,
                "precision": prevalence,
                "recall": selected_count / len(target),
                "lift": 1.0,
                "note": "all probabilities tied; values are random-selection expectations",
            }
        else:
            selected = ranking_order[:selected_count]
            selected_positives = int(np.sum(target[selected]))
            precision = selected_positives / selected_count
            recall = selected_positives / int(np.sum(target))
            top_fraction_metrics[f"top_{int(fraction * 100)}pct"] = {
                "selected_rows": selected_count,
                "selected_positives": selected_positives,
                "precision": precision,
                "recall": recall,
                "lift": precision / prevalence,
            }
    return {
        "rows": len(target),
        "positives": int(np.sum(target)),
        "prevalence": prevalence,
        "mean_predicted_probability": float(np.mean(probability)),
        "roc_auc": float(roc_auc_score(target, probability)),
        "average_precision": float(average_precision_score(target, probability)),
        "log_loss": float(log_loss(target, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(target, probability)),
        "expected_calibration_error_10_equal_frequency_bins": (
            expected_calibration_error
        ),
        "top_fraction_metrics": top_fraction_metrics,
        "calibration_bins": bins,
    }


def _coefficient_summary(classifier: SGDClassifier) -> dict[str, Any]:
    coefficients = classifier.coef_[0]
    rows = [
        {"feature": name, "standardized_coefficient": float(value)}
        for name, value in zip(
            TRANSFORMED_FEATURE_NAMES, coefficients, strict=True
        )
    ]
    return {
        "intercept": float(classifier.intercept_[0]),
        "top_positive": sorted(
            rows, key=lambda row: row["standardized_coefficient"], reverse=True
        )[:15],
        "top_negative": sorted(
            rows, key=lambda row: row["standardized_coefficient"]
        )[:15],
    }


def _write_model_bundle(
    model_path: Path,
    bundle: dict[str, Any],
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{model_path.stem}-",
        suffix=model_path.suffix,
        dir=model_path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink()
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        os.replace(temporary_path, model_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def train_baseline(
    feature_path: Path,
    assignment_path: Path,
    model_path: Path,
    *,
    epochs: int = 3,
    batch_size: int = 100_000,
    alpha: float = 1e-5,
    random_seed: int = 42,
    memory_limit: str = "4GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    feature_path = feature_path.resolve()
    assignment_path = assignment_path.resolve()
    model_path = model_path.resolve()
    for path in (feature_path, assignment_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
    if model_path.exists() and not overwrite:
        raise FileExistsError(
            f"Model already exists: {model_path}. Use --overwrite to replace it."
        )
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size < 100:
        raise ValueError("batch_size must be at least 100.")
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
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
        connection.execute(f"SET threads = {int(threads)}")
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

        print("[1/6] Validating module 5 features and module 6 splits ...", flush=True)
        source_checks = _validate_sources(connection)
        _create_modeling_view(connection)

        print("[2/6] Fitting train-only feature scaling in batches ...", flush=True)
        scaler = StandardScaler()
        scaling_rows = 0
        for features, _ in _iter_batches(connection, "train", batch_size):
            scaler.partial_fit(features)
            scaling_rows += len(features)

        train_class_row = next(
            row
            for row in source_checks["train_validation_class_checks"]
            if row["split"] == "train"
        )
        train_prevalence = train_class_row["positives"] / train_class_row["rows"]
        classifier = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=alpha,
            fit_intercept=True,
            learning_rate="optimal",
            average=True,
            random_state=random_seed,
            tol=None,
        )
        best_classifier: SGDClassifier | None = None
        best_epoch = 0
        best_log_loss = math.inf
        epoch_history: list[dict[str, Any]] = []

        print("[3/6] Training incremental logistic baseline ...", flush=True)
        classes = np.array([0, 1], dtype=np.uint8)
        first_batch = True
        for epoch in range(1, epochs + 1):
            trained_rows = 0
            batch_number = 0
            for features, target in _iter_batches(connection, "train", batch_size):
                transformed = scaler.transform(features)
                rng = np.random.default_rng(random_seed + epoch * 10_000 + batch_number)
                order = rng.permutation(len(target))
                if first_batch:
                    classifier.partial_fit(
                        transformed[order], target[order], classes=classes
                    )
                    first_batch = False
                else:
                    classifier.partial_fit(transformed[order], target[order])
                trained_rows += len(target)
                batch_number += 1

            validation_target, validation_probability = _collect_predictions(
                connection,
                "validation",
                batch_size,
                scaler,
                classifier,
            )
            epoch_metrics = evaluate_probabilities(
                validation_target, validation_probability
            )
            epoch_history.append({"epoch": epoch, "trained_rows": trained_rows, **epoch_metrics})
            print(
                "      epoch "
                f"{epoch}/{epochs}: validation log_loss={epoch_metrics['log_loss']:.6f}, "
                f"AP={epoch_metrics['average_precision']:.6f}",
                flush=True,
            )
            if epoch_metrics["log_loss"] < best_log_loss:
                best_log_loss = epoch_metrics["log_loss"]
                best_epoch = epoch
                best_classifier = copy.deepcopy(classifier)

        if best_classifier is None:
            raise BaselineTrainingError("No baseline model was selected.")

        print("[4/6] Comparing against the constant-probability baseline ...", flush=True)
        validation_target, validation_probability = _collect_predictions(
            connection,
            "validation",
            batch_size,
            scaler,
            best_classifier,
        )
        constant_probability = np.full(
            len(validation_target), train_prevalence, dtype=np.float64
        )
        constant_metrics = evaluate_probabilities(
            validation_target, constant_probability
        )
        logistic_metrics = evaluate_probabilities(
            validation_target, validation_probability
        )
        improvement = {
            "average_precision_absolute_gain": (
                logistic_metrics["average_precision"]
                - constant_metrics["average_precision"]
            ),
            "average_precision_multiple_over_constant": (
                logistic_metrics["average_precision"]
                / constant_metrics["average_precision"]
            ),
            "log_loss_reduction": (
                constant_metrics["log_loss"] - logistic_metrics["log_loss"]
            ),
            "brier_score_reduction": (
                constant_metrics["brier_score"] - logistic_metrics["brier_score"]
            ),
        }

        print("[5/6] Saving the selected model bundle ...", flush=True)
        model_bundle = {
            "model_name": "incremental_logistic_baseline",
            "created_at_utc": datetime.now(tz=UTC).isoformat(),
            "classifier": best_classifier,
            "scaler": scaler,
            "raw_feature_columns": RAW_FEATURE_COLUMNS,
            "excluded_category_columns": EXCLUDED_CATEGORY_COLUMNS,
            "transformed_feature_names": TRANSFORMED_FEATURE_NAMES,
            "train_prevalence": train_prevalence,
            "selected_epoch": best_epoch,
            "random_seed": random_seed,
            "sklearn_version": sklearn.__version__,
        }
        _write_model_bundle(model_path, model_bundle)
        print("[6/6] Building validation-only baseline report ...", flush=True)
    finally:
        connection.close()

    invariants = {
        "scaler_fitted_on_all_training_rows": (
            scaling_rows == source_checks["assignment_checks"]["train_rows"]
        ),
        "validation_predictions_cover_validation_split": (
            len(validation_target)
            == source_checks["assignment_checks"]["validation_rows"]
        ),
        "test_predictions_not_generated": True,
        "probabilities_are_finite_and_bounded": (
            np.isfinite(validation_probability).all()
            and np.all((validation_probability >= 0) & (validation_probability <= 1))
        ),
        "saved_model_exists": model_path.is_file(),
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
            "model": "SGDClassifier(loss='log_loss', average=True)",
            "epochs": epochs,
            "batch_size": batch_size,
            "alpha": alpha,
            "random_seed": random_seed,
            "class_weight": None,
            "selection_metric": "validation log_loss (lower is better)",
            "memory_limit": memory_limit.upper(),
            "threads": threads,
        },
        "inputs": {
            "features": str(feature_path),
            "split_assignments": str(assignment_path),
        },
        "model_output": str(model_path),
        "model_size_mb": round(model_path.stat().st_size / 1024**2, 3),
        "source_checks": source_checks,
        "feature_policy": {
            "raw_candidate_feature_count": len(RAW_FEATURE_COLUMNS),
            "linear_model_feature_count": len(TRANSFORMED_FEATURE_NAMES),
            "excluded_unordered_category_ids": EXCLUDED_CATEGORY_COLUMNS,
            "log1p_columns": LOG1P_COLUMNS,
            "rate_columns": RATE_COLUMNS,
            "binary_columns": BINARY_COLUMNS,
            "passthrough_columns": PASSTHROUGH_COLUMNS,
            "cyclic_columns": CYCLIC_COLUMNS,
            "missing_numeric_rule": "fill with zero; retain existing state/missing flags",
            "scaling_rule": "StandardScaler fit on train only",
        },
        "train_prevalence": train_prevalence,
        "selected_epoch": best_epoch,
        "epoch_history": epoch_history,
        "validation_results": {
            "constant_train_prevalence": constant_metrics,
            "incremental_logistic": logistic_metrics,
            "improvement": improvement,
        },
        "coefficient_summary": _coefficient_summary(best_classifier),
        "test_policy": {
            "test_rows_reserved": source_checks["assignment_checks"]["test_rows"],
            "test_predictions_generated": False,
            "reason": "reserve test for final evaluation after model and calibration choices",
        },
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
    }
    if not report["all_invariants_passed"]:
        raise BaselineTrainingError(
            "Module 7 invariants failed: "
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
    constant = report["validation_results"]["constant_train_prevalence"]
    logistic = report["validation_results"]["incremental_logistic"]
    improvement = report["validation_results"]["improvement"]
    epoch_rows = "\n".join(
        "| {epoch} | {loss:.6f} | {ap:.6f} | {auc:.6f} | {brier:.6f} |".format(
            epoch=row["epoch"],
            loss=row["log_loss"],
            ap=row["average_precision"],
            auc=row["roc_auc"],
            brier=row["brier_score"],
        )
        for row in report["epoch_history"]
    )
    invariant_rows = "\n".join(
        f"| `{name}` | {_fmt(passed)} |"
        for name, passed in report["invariants"].items()
    )
    positive_rows = "\n".join(
        f"| `{row['feature']}` | {row['standardized_coefficient']:.6f} |"
        for row in report["coefficient_summary"]["top_positive"][:10]
    )
    negative_rows = "\n".join(
        f"| `{row['feature']}` | {row['standardized_coefficient']:.6f} |"
        for row in report["coefficient_summary"]["top_negative"][:10]
    )
    return f"""# 模块 7：基线模型报告

状态：**{report['status']}**  
生成时间（UTC）：{report['generated_at_utc']}  
运行时间：{_fmt(report['elapsed_seconds'])} 秒

## 1. 验证集结果

| 模型 | ROC-AUC | Average Precision | Log Loss | Brier Score | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练集购买率常数 | {constant['roc_auc']:.6f} | {constant['average_precision']:.6f} | {constant['log_loss']:.6f} | {constant['brier_score']:.6f} | {constant['expected_calibration_error_10_equal_frequency_bins']:.6f} |
| 增量逻辑回归 | {logistic['roc_auc']:.6f} | {logistic['average_precision']:.6f} | {logistic['log_loss']:.6f} | {logistic['brier_score']:.6f} | {logistic['expected_calibration_error_10_equal_frequency_bins']:.6f} |

- AP相对常数基线倍数：{improvement['average_precision_multiple_over_constant']:.3f}
- Log Loss降低：{improvement['log_loss_reduction']:.6f}
- Brier Score降低：{improvement['brier_score_reduction']:.6f}
- 选中轮次：{report['selected_epoch']}

## 2. 训练轮次

| 轮次 | 验证Log Loss | AP | ROC-AUC | Brier |
| ---: | ---: | ---: | ---: | ---: |
{epoch_rows}

## 3. 标准化系数

### 正向系数

| 特征 | 系数 |
| --- | ---: |
{positive_rows}

### 负向系数

| 特征 | 系数 |
| --- | ---: |
{negative_rows}

系数反映线性相关关系，不直接代表因果影响。类别编号未作为连续数值进入逻辑回归。

## 4. 不变量

| 检查 | 结果 |
| --- | --- |
{invariant_rows}

本模块只评价验证集。测试集保留到模型、校准和业务决策方案全部确定后再使用。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module7_baseline_report.json"
    markdown_path = report_dir / "module7_baseline_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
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
        "--model-output",
        type=Path,
        default=Path("models/baseline_logistic.joblib"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--alpha", type=float, default=1e-5)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = train_baseline(
            args.features,
            args.split_assignments,
            args.model_output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            alpha=args.alpha,
            random_seed=args.random_seed,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (
        BaselineTrainingError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
        duckdb.Error,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Status: {report['status']}")
    print(f"Model: {report['model_output']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
