"""Align features with the 15-minute target and create chronological splits.

Run after modules 3 and 5:

    python src/build_time_splits.py

The output is a lightweight assignment table. Feature values remain in the
module 5 Parquet and are joined by snapshot_id during model training.
"""

from __future__ import annotations

import argparse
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

try:
    from .build_behavior_features import IDENTIFIER_COLUMNS
    from .build_item_features import (
        BEHAVIOR_FEATURE_COLUMNS,
        ITEM_FEATURE_COLUMNS,
    )
except ImportError:
    from build_behavior_features import IDENTIFIER_COLUMNS
    from build_item_features import BEHAVIOR_FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS


MAIN_HORIZON_MS = 15 * 60 * 1000
DEFAULT_TRAIN_FRACTION = 0.70
DEFAULT_VALIDATION_FRACTION = 0.15
FEATURE_COLUMNS = BEHAVIOR_FEATURE_COLUMNS + ITEM_FEATURE_COLUMNS
EXPECTED_FEATURE_COLUMNS = IDENTIFIER_COLUMNS + FEATURE_COLUMNS
LABEL_REQUIRED_COLUMNS = {
    "snapshot_id",
    "source_event_id",
    "timestamp_ms",
    "visitorid",
    "itemid",
    "session_number",
    "session_id",
    "is_observed_15m",
    "label_purchase_15m",
}
ASSIGNMENT_COLUMNS = [
    "snapshot_id",
    "timestamp_ms",
    "split",
    "target_purchase_15m",
]
MODEL_SPLITS = ("train", "validation", "test")


class TimeSplitBuildError(RuntimeError):
    """Raised when leakage-safe time splits cannot be created."""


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
    if hasattr(value, "item"):
        return value.item()
    return value


def _validate_sources(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    feature_columns = _columns(connection, "snapshot_features")
    if feature_columns != EXPECTED_FEATURE_COLUMNS:
        raise TimeSplitBuildError(
            "Module 5 feature schema does not match its whitelist. "
            f"Expected {EXPECTED_FEATURE_COLUMNS}, got {feature_columns}."
        )

    label_columns = _columns(connection, "snapshots_labeled")
    missing_label_columns = sorted(LABEL_REQUIRED_COLUMNS - set(label_columns))
    if missing_label_columns:
        raise TimeSplitBuildError(
            f"Module 3 labels are missing columns: {missing_label_columns}"
        )

    feature_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS feature_rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_feature_snapshot_ids,
            COUNT(*) FILTER (WHERE snapshot_id IS NULL)::BIGINT AS null_snapshot_ids,
            COUNT(*) FILTER (WHERE timestamp_ms IS NULL)::BIGINT AS null_timestamps
        FROM snapshot_features
        """,
    )
    label_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS label_rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_label_snapshot_ids,
            COUNT(*) FILTER (WHERE snapshot_id IS NULL)::BIGINT AS null_snapshot_ids,
            COUNT(*) FILTER (
                WHERE is_observed_15m AND label_purchase_15m IS NULL
            )::BIGINT AS observed_null_targets,
            COUNT(*) FILTER (
                WHERE NOT is_observed_15m AND label_purchase_15m IS NOT NULL
            )::BIGINT AS censored_nonnull_targets,
            COUNT(*) FILTER (WHERE is_observed_15m)::BIGINT AS observed_rows,
            COUNT(*) FILTER (WHERE NOT is_observed_15m)::BIGINT AS censored_rows
        FROM snapshots_labeled
        """,
    )
    alignment_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*) FILTER (WHERE features.snapshot_id IS NULL)::BIGINT
                AS labels_without_features,
            COUNT(*) FILTER (WHERE labels.snapshot_id IS NULL)::BIGINT
                AS features_without_labels,
            COUNT(*) FILTER (
                WHERE features.snapshot_id IS NOT NULL
                  AND labels.snapshot_id IS NOT NULL
                  AND (
                      features.source_event_id IS DISTINCT FROM labels.source_event_id
                      OR features.timestamp_ms IS DISTINCT FROM labels.timestamp_ms
                      OR features.visitorid IS DISTINCT FROM labels.visitorid
                      OR features.itemid IS DISTINCT FROM labels.itemid
                      OR features.session_number IS DISTINCT FROM labels.session_number
                      OR features.session_id IS DISTINCT FROM labels.session_id
                  )
            )::BIGINT AS identifier_mismatches
        FROM snapshot_features AS features
        FULL OUTER JOIN snapshots_labeled AS labels
          USING (snapshot_id)
        """,
    )
    invalid = {
        "duplicate_feature_snapshot_ids": (
            feature_checks["feature_rows"]
            - feature_checks["unique_feature_snapshot_ids"]
        ),
        "feature_null_snapshot_ids": feature_checks["null_snapshot_ids"],
        "feature_null_timestamps": feature_checks["null_timestamps"],
        "duplicate_label_snapshot_ids": (
            label_checks["label_rows"] - label_checks["unique_label_snapshot_ids"]
        ),
        "label_null_snapshot_ids": label_checks["null_snapshot_ids"],
        "observed_null_targets": label_checks["observed_null_targets"],
        "censored_nonnull_targets": label_checks["censored_nonnull_targets"],
        **alignment_checks,
    }
    invalid = {key: value for key, value in invalid.items() if value}
    if invalid:
        raise TimeSplitBuildError(
            "Module 3 and module 5 inputs failed alignment validation: "
            + json.dumps(invalid, ensure_ascii=False)
        )
    return {
        "feature_checks": feature_checks,
        "label_checks": label_checks,
        "alignment_checks": alignment_checks,
    }


def _resolve_boundaries(
    connection: duckdb.DuckDBPyConnection,
    train_fraction: float,
    validation_fraction: float,
    validation_start_ms: int | None,
    test_start_ms: int | None,
) -> dict[str, Any]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1.")
    if (validation_start_ms is None) != (test_start_ms is None):
        raise ValueError(
            "validation_start_ms and test_start_ms must be supplied together."
        )

    observed_range = _fetch_one_dict(
        connection,
        """
        SELECT
            MIN(timestamp_ms)::BIGINT AS observed_start_timestamp_ms,
            MAX(timestamp_ms)::BIGINT AS observed_end_timestamp_ms
        FROM snapshots_labeled
        WHERE is_observed_15m
        """,
    )
    if observed_range["observed_start_timestamp_ms"] is None:
        raise TimeSplitBuildError("No fully observed 15-minute labels are available.")

    if validation_start_ms is None:
        test_quantile = train_fraction + validation_fraction
        derived = _fetch_one_dict(
            connection,
            f"""
            SELECT
                QUANTILE_DISC(timestamp_ms, {train_fraction:.12f})::BIGINT
                    AS validation_start_timestamp_ms,
                QUANTILE_DISC(timestamp_ms, {test_quantile:.12f})::BIGINT
                    AS test_start_timestamp_ms
            FROM snapshots_labeled
            WHERE is_observed_15m
            """,
        )
        validation_start_ms = derived["validation_start_timestamp_ms"]
        test_start_ms = derived["test_start_timestamp_ms"]
        boundary_source = "observed snapshot timestamp quantiles"
    else:
        validation_start_ms = int(validation_start_ms)
        test_start_ms = int(test_start_ms)
        boundary_source = "explicit command-line timestamps"

    start_ms = observed_range["observed_start_timestamp_ms"]
    end_ms = observed_range["observed_end_timestamp_ms"]
    if not start_ms < validation_start_ms < test_start_ms <= end_ms:
        raise TimeSplitBuildError(
            "Split boundaries must satisfy observed_start < validation_start "
            "< test_start <= observed_end."
        )
    return {
        **observed_range,
        "validation_start_timestamp_ms": validation_start_ms,
        "validation_start_time_utc": datetime.fromtimestamp(
            validation_start_ms / 1000, tz=UTC
        ),
        "test_start_timestamp_ms": test_start_ms,
        "test_start_time_utc": datetime.fromtimestamp(test_start_ms / 1000, tz=UTC),
        "boundary_source": boundary_source,
    }


def _build_splits(
    connection: duckdb.DuckDBPyConnection,
    validation_start_ms: int,
    test_start_ms: int,
) -> None:
    train_end_exclusive = validation_start_ms - MAIN_HORIZON_MS
    validation_end_exclusive = test_start_ms - MAIN_HORIZON_MS
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE split_work AS
        SELECT
            labels.snapshot_id,
            labels.timestamp_ms,
            CASE
                WHEN labels.timestamp_ms < {train_end_exclusive} THEN 'train'
                WHEN labels.timestamp_ms < {validation_start_ms}
                    THEN 'purged_train_validation'
                WHEN labels.timestamp_ms < {validation_end_exclusive}
                    THEN 'validation'
                WHEN labels.timestamp_ms < {test_start_ms}
                    THEN 'purged_validation_test'
                ELSE 'test'
            END AS partition_status,
            CAST(labels.label_purchase_15m AS UTINYINT) AS target_purchase_15m
        FROM snapshots_labeled AS labels
        WHERE labels.is_observed_15m
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE model_assignments_work AS
        SELECT
            snapshot_id,
            timestamp_ms,
            partition_status AS split,
            target_purchase_15m
        FROM split_work
        WHERE partition_status IN ('train', 'validation', 'test')
        ORDER BY snapshot_id
        """
    )


def _audit(
    connection: duckdb.DuckDBPyConnection,
    source_checks: dict[str, Any],
    boundaries: dict[str, Any],
) -> dict[str, Any]:
    split_statistics = _fetch_all_dicts(
        connection,
        """
        SELECT
            assignment.split,
            COUNT(*)::BIGINT AS snapshot_count,
            COUNT(*) FILTER (WHERE assignment.target_purchase_15m = 1)::BIGINT
                AS positives,
            COUNT(*) FILTER (WHERE assignment.target_purchase_15m = 0)::BIGINT
                AS negatives,
            AVG(assignment.target_purchase_15m)::DOUBLE AS positive_rate,
            COUNT(DISTINCT features.visitorid)::BIGINT AS unique_visitors,
            COUNT(DISTINCT features.itemid)::BIGINT AS unique_items,
            COUNT(*) FILTER (
                WHERE features.current_event_is_addtocart
            )::BIGINT AS addtocart_snapshots,
            MIN(assignment.timestamp_ms)::BIGINT AS start_timestamp_ms,
            MAX(assignment.timestamp_ms)::BIGINT AS end_timestamp_ms,
            CAST(
                MIN(features.event_time_utc) AT TIME ZONE 'UTC' AS VARCHAR
            ) AS start_time_utc,
            CAST(
                MAX(features.event_time_utc) AT TIME ZONE 'UTC' AS VARCHAR
            ) AS end_time_utc
        FROM model_assignments_work AS assignment
        JOIN snapshot_features AS features USING (snapshot_id)
        GROUP BY assignment.split
        ORDER BY CASE assignment.split
            WHEN 'train' THEN 1 WHEN 'validation' THEN 2 ELSE 3 END
        """,
    )
    excluded = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*) FILTER (
                WHERE partition_status = 'purged_train_validation'
            )::BIGINT AS purged_train_validation_rows,
            COUNT(*) FILTER (
                WHERE partition_status = 'purged_validation_test'
            )::BIGINT AS purged_validation_test_rows,
            COUNT(*) FILTER (
                WHERE partition_status LIKE 'purged%'
                  AND target_purchase_15m = 1
            )::BIGINT AS purged_positive_rows
        FROM split_work
        """,
    )
    excluded["right_censored_rows"] = source_checks["label_checks"]["censored_rows"]

    assignment_summary = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS modeling_rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
            COUNT(*) FILTER (WHERE target_purchase_15m IS NULL)::BIGINT
                AS null_targets,
            COUNT(*) FILTER (
                WHERE split NOT IN ('train', 'validation', 'test')
            )::BIGINT AS invalid_split_names
        FROM model_assignments_work
        """,
    )
    boundary_violations = _fetch_one_dict(
        connection,
        f"""
        SELECT
            COUNT(*) FILTER (
                WHERE split = 'train'
                  AND timestamp_ms + {MAIN_HORIZON_MS}
                      >= {boundaries['validation_start_timestamp_ms']}
            )::BIGINT AS train_targets_touching_validation,
            COUNT(*) FILTER (
                WHERE split = 'validation'
                  AND timestamp_ms + {MAIN_HORIZON_MS}
                      >= {boundaries['test_start_timestamp_ms']}
            )::BIGINT AS validation_targets_touching_test,
            COUNT(*) FILTER (
                WHERE split = 'validation'
                  AND timestamp_ms < {boundaries['validation_start_timestamp_ms']}
            )::BIGINT AS validation_rows_before_boundary,
            COUNT(*) FILTER (
                WHERE split = 'test'
                  AND timestamp_ms < {boundaries['test_start_timestamp_ms']}
            )::BIGINT AS test_rows_before_boundary
        FROM model_assignments_work
        """,
    )
    output_columns = _columns(connection, "model_assignments_work")
    split_names = {row["split"] for row in split_statistics}
    each_split_has_both_classes = all(
        row["positives"] > 0 and row["negatives"] > 0
        for row in split_statistics
    )
    observed_rows = source_checks["label_checks"]["observed_rows"]
    purged_rows = (
        excluded["purged_train_validation_rows"]
        + excluded["purged_validation_test_rows"]
    )
    invariants = {
        "assignment_schema_matches_whitelist": output_columns == ASSIGNMENT_COLUMNS,
        "one_assignment_per_modeling_snapshot": (
            assignment_summary["modeling_rows"]
            == assignment_summary["unique_snapshot_ids"]
        ),
        "all_targets_are_observed_and_nonnull": assignment_summary["null_targets"] == 0,
        "all_three_splits_exist": split_names == set(MODEL_SPLITS),
        "split_names_are_valid": assignment_summary["invalid_split_names"] == 0,
        "each_split_has_positive_and_negative_examples": each_split_has_both_classes,
        "observed_rows_are_assigned_or_purged": (
            assignment_summary["modeling_rows"] + purged_rows == observed_rows
        ),
        "train_target_windows_end_before_validation": (
            boundary_violations["train_targets_touching_validation"] == 0
        ),
        "validation_target_windows_end_before_test": (
            boundary_violations["validation_targets_touching_test"] == 0
        ),
        "split_timestamps_follow_boundaries": (
            boundary_violations["validation_rows_before_boundary"] == 0
            and boundary_violations["test_rows_before_boundary"] == 0
        ),
    }
    return {
        "assignment_summary": assignment_summary,
        "split_statistics": split_statistics,
        "excluded_rows": excluded,
        "boundary_violations": boundary_violations,
        "assignment_columns": output_columns,
        "feature_columns_for_later_modeling": FEATURE_COLUMNS,
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
    }


def _copy_output(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
    expected_rows: int,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-",
        suffix=".parquet",
        dir=output_path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink()
    try:
        connection.execute(
            f"""
            COPY (
                SELECT * FROM model_assignments_work ORDER BY snapshot_id
            ) TO {_sql_string(temporary_path.resolve().as_posix())}
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        checks = _fetch_one_dict(
            connection,
            f"""
            SELECT
                COUNT(*)::BIGINT AS parquet_row_count,
                COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids
            FROM read_parquet({_sql_string(temporary_path.resolve().as_posix())})
            """,
        )
        if (
            checks["parquet_row_count"] != expected_rows
            or checks["unique_snapshot_ids"] != expected_rows
        ):
            raise TimeSplitBuildError(
                "Written split assignment Parquet failed validation: "
                + json.dumps(checks, ensure_ascii=False)
            )
        os.replace(temporary_path, output_path)
        return checks
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def build_time_splits(
    feature_path: Path,
    label_path: Path,
    output_path: Path,
    *,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    validation_start_ms: int | None = None,
    test_start_ms: int | None = None,
    memory_limit: str = "4GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    feature_path = feature_path.resolve()
    label_path = label_path.resolve()
    output_path = output_path.resolve()
    for path in (feature_path, label_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )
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
            f"CREATE TEMP VIEW snapshots_labeled AS SELECT * FROM "
            f"read_parquet({_sql_string(label_path.as_posix())})"
        )

        print("[1/5] Validating feature and label alignment ...", flush=True)
        source_checks = _validate_sources(connection)
        print("[2/5] Resolving chronological split boundaries ...", flush=True)
        boundaries = _resolve_boundaries(
            connection,
            train_fraction,
            validation_fraction,
            validation_start_ms,
            test_start_ms,
        )
        print("[3/5] Assigning splits and purging 15-minute boundaries ...", flush=True)
        _build_splits(
            connection,
            boundaries["validation_start_timestamp_ms"],
            boundaries["test_start_timestamp_ms"],
        )
        print("[4/5] Auditing split balance and leakage boundaries ...", flush=True)
        audit = _audit(connection, source_checks, boundaries)
        if not audit["all_invariants_passed"]:
            raise TimeSplitBuildError(
                "Module 6 invariants failed: "
                + json.dumps(audit["invariants"], ensure_ascii=False)
            )
        print("[5/5] Writing split assignment Parquet ...", flush=True)
        output_checks = _copy_output(
            connection,
            output_path,
            audit["assignment_summary"]["modeling_rows"],
        )
        audit["output_checks"] = output_checks
        audit["invariants"]["parquet_rows_match_assignments"] = (
            output_checks["parquet_row_count"]
            == audit["assignment_summary"]["modeling_rows"]
        )
        audit["all_invariants_passed"] = all(audit["invariants"].values())
    finally:
        connection.close()

    report = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "status": "PASS",
        "runtime": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "platform": platform.platform(),
        },
        "settings": {
            "main_label": "label_purchase_15m",
            "label_interval": "(t, t + 15 minutes]",
            "purge_horizon_ms": MAIN_HORIZON_MS,
            "train_fraction": train_fraction,
            "validation_fraction": validation_fraction,
            "test_fraction": 1 - train_fraction - validation_fraction,
            "memory_limit": memory_limit.upper(),
            "threads": threads,
        },
        "inputs": {
            "features": str(feature_path),
            "labels": str(label_path),
        },
        "output": str(output_path),
        "output_size_mb": round(output_path.stat().st_size / 1024**2, 3),
        "source_checks": source_checks,
        "boundaries": boundaries,
        "audit": audit,
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
    }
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
    split_rows = "\n".join(
        "| {split} | {count} | {positives} | {rate:.4%} | {start} | {end} |".format(
            split=row["split"],
            count=_fmt(row["snapshot_count"]),
            positives=_fmt(row["positives"]),
            rate=row["positive_rate"],
            start=row["start_time_utc"],
            end=row["end_time_utc"],
        )
        for row in report["audit"]["split_statistics"]
    )
    invariant_rows = "\n".join(
        f"| `{name}` | {_fmt(passed)} |"
        for name, passed in report["audit"]["invariants"].items()
    )
    excluded = report["audit"]["excluded_rows"]
    boundaries = report["boundaries"]
    return f"""# 模块 6：时间切分报告

状态：**{report['status']}**  
生成时间（UTC）：{report['generated_at_utc']}  
运行时间：{_fmt(report['elapsed_seconds'])} 秒

## 1. 切分边界

- 边界来源：{boundaries['boundary_source']}
- 验证集开始：{boundaries['validation_start_time_utc']}
- 测试集开始：{boundaries['test_start_time_utc']}
- 主标签：`label_purchase_15m`
- 清除窗口：边界之前15分钟，右端点也排除

## 2. 各集合统计

| 集合 | 快照数 | 正例数 | 正例率 | 开始时间 | 结束时间 |
| --- | ---: | ---: | ---: | --- | --- |
{split_rows}

## 3. 排除样本

- 训练—验证边界清除：{_fmt(excluded['purged_train_validation_rows'])}
- 验证—测试边界清除：{_fmt(excluded['purged_validation_test_rows'])}
- 数据尾部右删失：{_fmt(excluded['right_censored_rows'])}
- 边界清除中的正例：{_fmt(excluded['purged_positive_rows'])}

## 4. 不变量

| 检查 | 结果 |
| --- | --- |
{invariant_rows}

输出仅保存 `snapshot_id`、时间、集合名称和15分钟目标。模块5特征保持独立，训练时按 `snapshot_id` 连接并使用56个特征白名单。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module6_time_split_report.json"
    markdown_path = report_dir / "module6_time_split_report.md"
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
        "--labels",
        type=Path,
        default=Path("data/processed/snapshots_labeled.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/snapshot_split_assignments.parquet"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
    )
    parser.add_argument("--validation-start-ms", type=int, default=None)
    parser.add_argument("--test-start-ms", type=int, default=None)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_time_splits(
            args.features,
            args.labels,
            args.output,
            train_fraction=args.train_fraction,
            validation_fraction=args.validation_fraction,
            validation_start_ms=args.validation_start_ms,
            test_start_ms=args.test_start_ms,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (
        TimeSplitBuildError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
        duckdb.Error,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Status: {report['status']}")
    print(f"Split assignments: {report['output']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
