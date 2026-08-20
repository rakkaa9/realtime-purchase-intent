"""Attach time-valid item and category features to behavioral snapshots.

Run after module 4:

    python src/build_item_features.py

Only categoryid and available are used from the anonymized property table.
Each snapshot receives the latest value whose property timestamp is less than
or equal to the prediction timestamp.
"""

from __future__ import annotations

import argparse
import csv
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
    from .build_behavior_features import FEATURE_COLUMNS as BEHAVIOR_FEATURE_COLUMNS
    from .build_behavior_features import IDENTIFIER_COLUMNS
except ImportError:
    from build_behavior_features import FEATURE_COLUMNS as BEHAVIOR_FEATURE_COLUMNS
    from build_behavior_features import IDENTIFIER_COLUMNS


PROPERTY_COLUMNS = ["timestamp", "itemid", "property", "value"]
CATEGORY_TREE_COLUMNS = ["categoryid", "parentid"]
ITEM_FEATURE_COLUMNS = [
    "item_category_id",
    "item_parent_category_id",
    "item_root_category_id",
    "item_category_depth",
    "item_available",
    "is_category_missing",
    "is_category_hierarchy_missing",
    "is_availability_missing",
    "category_age_days",
    "availability_age_days",
]
FORBIDDEN_OUTPUT_FRAGMENTS = (
    "label_",
    "next_purchase",
    "is_observed_",
    "milliseconds_to_next_purchase",
)


class ItemFeatureBuildError(RuntimeError):
    """Raised when time-valid item features cannot be built safely."""


def _sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _csv_scan(path: Path) -> str:
    return (
        "read_csv("
        f"{_sql_string(path.resolve().as_posix())}, "
        "header = true, all_varchar = true, auto_detect = true, "
        "sample_size = 20480, ignore_errors = false)"
    )


def _validate_header(path: Path, expected: list[str]) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            actual = next(reader)
        except StopIteration as exc:
            raise ItemFeatureBuildError(f"{path.name} is empty.") from exc
    if actual != expected:
        raise ItemFeatureBuildError(
            f"{path.name} header mismatch. Expected {expected}, got {actual}."
        )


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


def _validate_behavior_features(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    columns = _columns(connection, "behavior_features")
    expected = IDENTIFIER_COLUMNS + BEHAVIOR_FEATURE_COLUMNS
    if columns != expected:
        raise ItemFeatureBuildError(
            "Module 4 feature schema does not match its whitelist. "
            f"Expected {expected}, got {columns}."
        )
    checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS behavior_feature_rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
            COUNT(*) FILTER (WHERE itemid IS NULL)::BIGINT AS null_itemids,
            COUNT(*) FILTER (WHERE timestamp_ms IS NULL)::BIGINT AS null_timestamps
        FROM behavior_features
        """,
    )
    if (
        checks["behavior_feature_rows"] != checks["unique_snapshot_ids"]
        or checks["null_itemids"]
        or checks["null_timestamps"]
    ):
        raise ItemFeatureBuildError(
            "Module 4 features failed source validation: "
            + json.dumps(checks, ensure_ascii=False)
        )
    return checks


def _build_property_tables(
    connection: duckdb.DuckDBPyConnection,
    property_paths: list[Path],
    category_tree_path: Path,
) -> dict[str, Any]:
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE relevant_properties_raw AS "
        f"SELECT * FROM {_csv_scan(property_paths[0])} "
        "WHERE property IN ('categoryid', 'available') "
        "UNION ALL "
        f"SELECT * FROM {_csv_scan(property_paths[1])} "
        "WHERE property IN ('categoryid', 'available')"
    )
    property_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS relevant_property_rows,
            COUNT(*) FILTER (WHERE property = 'categoryid')::BIGINT AS category_rows,
            COUNT(*) FILTER (WHERE property = 'available')::BIGINT AS availability_rows,
            COUNT(*) FILTER (
                WHERE TRY_CAST(timestamp AS BIGINT) IS NULL
            )::BIGINT AS invalid_timestamps,
            COUNT(*) FILTER (
                WHERE TRY_CAST(itemid AS BIGINT) IS NULL
            )::BIGINT AS invalid_itemids,
            COUNT(*) FILTER (
                WHERE property = 'categoryid' AND TRY_CAST(value AS BIGINT) IS NULL
            )::BIGINT AS invalid_category_values,
            COUNT(*) FILTER (
                WHERE property = 'available'
                  AND (
                      TRY_CAST(value AS INTEGER) IS NULL
                      OR TRY_CAST(value AS INTEGER) NOT IN (0, 1)
                  )
            )::BIGINT AS invalid_availability_values
        FROM relevant_properties_raw
        """,
    )
    if any(
        property_checks[key]
        for key in (
            "invalid_timestamps",
            "invalid_itemids",
            "invalid_category_values",
            "invalid_availability_values",
        )
    ):
        raise ItemFeatureBuildError(
            "Relevant item properties failed validation: "
            + json.dumps(property_checks, ensure_ascii=False)
        )

    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE category_history AS
        SELECT
            CAST(itemid AS BIGINT) AS itemid,
            CAST(timestamp AS BIGINT) AS property_timestamp_ms,
            CAST(value AS BIGINT) AS category_id
        FROM relevant_properties_raw
        WHERE property = 'categoryid'
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE availability_history AS
        SELECT
            CAST(itemid AS BIGINT) AS itemid,
            CAST(timestamp AS BIGINT) AS property_timestamp_ms,
            CAST(value AS UTINYINT) AS available
        FROM relevant_properties_raw
        WHERE property = 'available'
        """
    )

    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE category_tree_typed AS
        SELECT
            CAST(categoryid AS BIGINT) AS categoryid,
            CAST(parentid AS BIGINT) AS parentid
        FROM {_csv_scan(category_tree_path)}
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE category_hierarchy AS
        WITH RECURSIVE hierarchy AS (
            SELECT
                categoryid,
                parentid,
                categoryid AS root_category_id,
                0::INTEGER AS category_depth
            FROM category_tree_typed
            WHERE parentid IS NULL

            UNION ALL

            SELECT
                child.categoryid,
                child.parentid,
                parent.root_category_id,
                parent.category_depth + 1
            FROM category_tree_typed AS child
            JOIN hierarchy AS parent
              ON child.parentid = parent.categoryid
        )
        SELECT * FROM hierarchy
        """
    )
    hierarchy_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            (SELECT COUNT(*) FROM category_tree_typed)::BIGINT AS category_tree_rows,
            (SELECT COUNT(*) FROM category_hierarchy)::BIGINT AS hierarchy_rows,
            (SELECT COUNT(DISTINCT categoryid) FROM category_hierarchy)::BIGINT
                AS unique_hierarchy_categories,
            (SELECT COUNT(*)
             FROM category_history AS history
             LEFT JOIN category_hierarchy AS hierarchy
               ON history.category_id = hierarchy.categoryid
             WHERE hierarchy.categoryid IS NULL)::BIGINT AS category_records_without_tree_node,
            (SELECT COUNT(DISTINCT history.category_id)
             FROM category_history AS history
             LEFT JOIN category_hierarchy AS hierarchy
               ON history.category_id = hierarchy.categoryid
             WHERE hierarchy.categoryid IS NULL)::BIGINT
                AS distinct_category_values_without_tree_node
        """,
    )
    if (
        hierarchy_checks["category_tree_rows"] != hierarchy_checks["hierarchy_rows"]
        or hierarchy_checks["hierarchy_rows"]
        != hierarchy_checks["unique_hierarchy_categories"]
    ):
        raise ItemFeatureBuildError(
            "Category hierarchy failed validation: "
            + json.dumps(hierarchy_checks, ensure_ascii=False)
        )
    return {"property_checks": property_checks, "hierarchy_checks": hierarchy_checks}


def _build_item_features(connection: duckdb.DuckDBPyConnection) -> None:
    behavior_select = ",\n            ".join(
        f"behavior.{column}" for column in IDENTIFIER_COLUMNS + BEHAVIOR_FEATURE_COLUMNS
    )
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE snapshot_features_work AS
        SELECT
            {behavior_select},
            category.category_id AS item_category_id,
            hierarchy.parentid AS item_parent_category_id,
            hierarchy.root_category_id AS item_root_category_id,
            hierarchy.category_depth AS item_category_depth,
            availability.available AS item_available,
            category.category_id IS NULL AS is_category_missing,
            category.category_id IS NOT NULL
                AND hierarchy.categoryid IS NULL AS is_category_hierarchy_missing,
            availability.available IS NULL AS is_availability_missing,
            (behavior.timestamp_ms - category.property_timestamp_ms) / 86400000.0
                AS category_age_days,
            (behavior.timestamp_ms - availability.property_timestamp_ms) / 86400000.0
                AS availability_age_days
        FROM behavior_features AS behavior
        ASOF LEFT JOIN category_history AS category
          ON behavior.itemid = category.itemid
         AND behavior.timestamp_ms >= category.property_timestamp_ms
        ASOF LEFT JOIN availability_history AS availability
          ON behavior.itemid = availability.itemid
         AND behavior.timestamp_ms >= availability.property_timestamp_ms
        LEFT JOIN category_hierarchy AS hierarchy
          ON category.category_id = hierarchy.categoryid
        ORDER BY behavior.snapshot_id
        """
    )


def _audit(
    connection: duckdb.DuckDBPyConnection,
    source_checks: dict[str, Any],
) -> dict[str, Any]:
    summary = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS feature_rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
            COUNT(*) FILTER (WHERE NOT is_category_missing)::BIGINT
                AS snapshots_with_category,
            COUNT(*) FILTER (WHERE is_category_hierarchy_missing)::BIGINT
                AS snapshots_with_unmapped_category,
            COUNT(*) FILTER (
                WHERE NOT is_category_missing
                  AND NOT is_category_hierarchy_missing
            )::BIGINT AS snapshots_with_category_hierarchy,
            COUNT(*) FILTER (WHERE NOT is_availability_missing)::BIGINT
                AS snapshots_with_availability,
            COUNT(*) FILTER (
                WHERE NOT is_category_missing AND NOT is_availability_missing
            )::BIGINT AS snapshots_with_both_properties,
            COUNT(*) FILTER (WHERE item_available = 1)::BIGINT AS available_snapshots,
            COUNT(*) FILTER (WHERE item_available = 0)::BIGINT AS unavailable_snapshots,
            COUNT(DISTINCT item_category_id)::BIGINT AS observed_categories,
            COUNT(DISTINCT item_root_category_id)::BIGINT AS observed_root_categories
        FROM snapshot_features_work
        """,
    )
    invalid = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*) FILTER (WHERE category_age_days < 0)::BIGINT
                AS future_category_assignments,
            COUNT(*) FILTER (WHERE availability_age_days < 0)::BIGINT
                AS future_availability_assignments,
            COUNT(*) FILTER (
                WHERE tree.categoryid IS NOT NULL
                  AND features.item_root_category_id IS NULL
            )::BIGINT AS known_categories_without_hierarchy,
            COUNT(*) FILTER (
                WHERE features.is_category_missing
                    <> (features.item_category_id IS NULL)
            )::BIGINT AS inconsistent_category_missing_flags,
            COUNT(*) FILTER (
                WHERE features.is_category_hierarchy_missing
                    <> (
                        features.item_category_id IS NOT NULL
                        AND features.item_root_category_id IS NULL
                    )
            )::BIGINT AS inconsistent_hierarchy_missing_flags,
            COUNT(*) FILTER (
                WHERE features.is_availability_missing
                    <> (features.item_available IS NULL)
            )::BIGINT AS inconsistent_availability_missing_flags
        FROM snapshot_features_work AS features
        LEFT JOIN category_tree_typed AS tree
          ON features.item_category_id = tree.categoryid
        """,
    )
    distributions = _fetch_one_dict(
        connection,
        """
        SELECT
            QUANTILE_CONT(category_age_days, 0.50) AS category_age_days_p50,
            QUANTILE_CONT(category_age_days, 0.90) AS category_age_days_p90,
            QUANTILE_CONT(category_age_days, 0.99) AS category_age_days_p99,
            QUANTILE_CONT(availability_age_days, 0.50) AS availability_age_days_p50,
            QUANTILE_CONT(availability_age_days, 0.90) AS availability_age_days_p90,
            QUANTILE_CONT(availability_age_days, 0.99) AS availability_age_days_p99,
            QUANTILE_CONT(item_category_depth, 0.50) AS category_depth_p50,
            QUANTILE_CONT(item_category_depth, 0.90) AS category_depth_p90
        FROM snapshot_features_work
        """,
    )
    output_columns = _columns(connection, "snapshot_features_work")
    expected_columns = IDENTIFIER_COLUMNS + BEHAVIOR_FEATURE_COLUMNS + ITEM_FEATURE_COLUMNS
    forbidden = [
        column
        for column in output_columns
        if any(fragment in column for fragment in FORBIDDEN_OUTPUT_FRAGMENTS)
    ]
    invariants = {
        "one_output_row_per_behavior_snapshot": (
            summary["feature_rows"] == source_checks["behavior_feature_rows"]
            and summary["unique_snapshot_ids"] == source_checks["behavior_feature_rows"]
        ),
        "feature_schema_matches_whitelist": output_columns == expected_columns,
        "no_future_or_label_columns": not forbidden,
        "property_timestamps_do_not_exceed_snapshot_time": (
            invalid["future_category_assignments"] == 0
            and invalid["future_availability_assignments"] == 0
        ),
        "known_tree_categories_have_complete_hierarchy": (
            invalid["known_categories_without_hierarchy"] == 0
        ),
        "missing_flags_match_null_values": (
            invalid["inconsistent_category_missing_flags"] == 0
            and invalid["inconsistent_hierarchy_missing_flags"] == 0
            and invalid["inconsistent_availability_missing_flags"] == 0
        ),
    }
    return {
        "summary": summary,
        "invalid_checks": invalid,
        "feature_distributions": distributions,
        "identifier_columns": IDENTIFIER_COLUMNS,
        "behavior_feature_columns": BEHAVIOR_FEATURE_COLUMNS,
        "item_feature_columns": ITEM_FEATURE_COLUMNS,
        "all_feature_columns": BEHAVIOR_FEATURE_COLUMNS + ITEM_FEATURE_COLUMNS,
        "output_columns": output_columns,
        "forbidden_columns_found": forbidden,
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
                SELECT * FROM snapshot_features_work ORDER BY snapshot_id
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
            raise ItemFeatureBuildError(
                "Written final feature Parquet failed validation: "
                + json.dumps(checks, ensure_ascii=False)
            )
        os.replace(temporary_path, output_path)
        return checks
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def build_item_features(
    behavior_features_path: Path,
    property_paths: list[Path],
    category_tree_path: Path,
    output_path: Path,
    *,
    memory_limit: str = "4GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    behavior_features_path = behavior_features_path.resolve()
    property_paths = [path.resolve() for path in property_paths]
    category_tree_path = category_tree_path.resolve()
    output_path = output_path.resolve()
    for path in [behavior_features_path, *property_paths, category_tree_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
    if len(property_paths) != 2:
        raise ValueError("Exactly two item property files are required.")
    for path in property_paths:
        _validate_header(path, PROPERTY_COLUMNS)
    _validate_header(category_tree_path, CATEGORY_TREE_COLUMNS)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace derived output."
        )
    if not re.fullmatch(r"[1-9][0-9]*(?:MB|GB)", memory_limit.upper()):
        raise ValueError("memory_limit must look like '512MB' or '4GB'.")
    if threads is None:
        threads = max(1, min(8, os.cpu_count() or 1))
    if threads < 1:
        raise ValueError("threads must be at least 1.")
    if temp_dir is None:
        temp_dir = behavior_features_path.parent.parent / "interim" / "duckdb_temp"
    temp_dir = temp_dir.resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"SET memory_limit = {_sql_string(memory_limit.upper())}")
        connection.execute(f"SET threads = {int(threads)}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET temp_directory = {_sql_string(temp_dir.as_posix())}")
        connection.execute(
            f"CREATE TEMP VIEW behavior_features AS "
            f"SELECT * FROM read_parquet({_sql_string(behavior_features_path.as_posix())})"
        )

        print("[1/5] Validating module 4 behavior features ...", flush=True)
        source_checks = _validate_behavior_features(connection)
        print("[2/5] Reading categoryid, available, and category hierarchy ...", flush=True)
        property_audit = _build_property_tables(
            connection, property_paths, category_tree_path
        )
        print("[3/5] Performing time-valid item property joins ...", flush=True)
        _build_item_features(connection)
        print("[4/5] Auditing coverage, hierarchy, and future leakage ...", flush=True)
        audit = _audit(connection, source_checks)
        if not audit["all_invariants_passed"]:
            raise ItemFeatureBuildError(
                "Module 5 invariants failed: "
                + json.dumps(audit["invariants"], ensure_ascii=False)
            )
        print("[5/5] Writing complete snapshot feature Parquet ...", flush=True)
        output_checks = _copy_output(
            connection,
            output_path,
            audit["summary"]["feature_rows"],
        )
        audit["output_checks"] = output_checks
        audit["invariants"]["parquet_rows_match_features"] = (
            output_checks["parquet_row_count"] == audit["summary"]["feature_rows"]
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
            "property_join_rule": "latest property timestamp <= snapshot timestamp",
            "selected_properties": ["categoryid", "available"],
            "memory_limit": memory_limit.upper(),
            "threads": threads,
        },
        "inputs": {
            "behavior_features": str(behavior_features_path),
            "property_files": [str(path) for path in property_paths],
            "category_tree": str(category_tree_path),
        },
        "output": str(output_path),
        "output_size_mb": round(output_path.stat().st_size / 1024**2, 3),
        "source_checks": source_checks,
        "property_audit": property_audit,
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
        return f"{value:,.3f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["audit"]["summary"]
    total = summary["feature_rows"]

    def ratio(count: int) -> str:
        return f"{count / total:.2%}" if total else "—"

    distribution_rows = "\n".join(
        f"| `{name}` | {_fmt(value)} |"
        for name, value in report["audit"]["feature_distributions"].items()
    )
    invariant_rows = "\n".join(
        f"| `{name}` | {_fmt(passed)} |"
        for name, passed in report["audit"]["invariants"].items()
    )
    item_feature_rows = "\n".join(
        f"| {index} | `{name}` |"
        for index, name in enumerate(report["audit"]["item_feature_columns"], start=1)
    )
    return f"""# 模块 5：时点有效商品属性报告

状态：**{report['status']}**  
生成时间（UTC）：{report['generated_at_utc']}  
运行时间：{_fmt(report['elapsed_seconds'])} 秒

## 1. 结果

- 快照特征行数：{_fmt(total)}
- 行为特征：{len(report['audit']['behavior_feature_columns'])}个
- 商品特征：{len(report['audit']['item_feature_columns'])}个
- 总特征：{len(report['audit']['all_feature_columns'])}个
- categoryid覆盖：{_fmt(summary['snapshots_with_category'])}（{ratio(summary['snapshots_with_category'])}）
- available覆盖：{_fmt(summary['snapshots_with_availability'])}（{ratio(summary['snapshots_with_availability'])}）
- 同时具备两种属性：{_fmt(summary['snapshots_with_both_properties'])}（{ratio(summary['snapshots_with_both_properties'])}）
- 类别存在但分类树未收录：{_fmt(summary['snapshots_with_unmapped_category'])}（{ratio(summary['snapshots_with_unmapped_category'])}）
- 输出：`{report['output']}`
- 输出大小：{_fmt(report['output_size_mb'])} MB

## 2. 连接规则

每个快照只读取同一商品中 `property_timestamp <= snapshot_timestamp` 的最近一条属性。属性恰好在预测时点更新时可以使用；预测之后才出现的属性保持缺失。

最后一次已知属性会持续沿用，并用 `category_age_days` 和 `availability_age_days` 记录其陈旧程度。

## 3. 商品特征

| 序号 | 特征 |
| ---: | --- |
{item_feature_rows}

## 4. 属性年龄与层级分布

| 统计量 | 数值 |
| --- | ---: |
{distribution_rows}

## 5. 不变量

| 检查 | 结果 |
| --- | --- |
{invariant_rows}

输出继续采用特征白名单，没有标签、观察期或下一次购买字段。缺失属性保留为 `NULL` 并提供缺失标记，不删除对应快照。若属性中的类别未被分类树收录，则保留原始类别编号，层级字段留空，并用 `is_category_hierarchy_missing` 标记。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module5_item_feature_report.json"
    markdown_path = report_dir / "module5_item_feature_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--behavior-features",
        type=Path,
        default=Path("data/processed/snapshot_behavior_features.parquet"),
    )
    parser.add_argument(
        "--property-part1",
        type=Path,
        default=Path("data/raw/item_properties_part1.csv"),
    )
    parser.add_argument(
        "--property-part2",
        type=Path,
        default=Path("data/raw/item_properties_part2.csv"),
    )
    parser.add_argument(
        "--category-tree",
        type=Path,
        default=Path("data/raw/category_tree.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/snapshot_features.parquet"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_item_features(
            args.behavior_features,
            [args.property_part1, args.property_part2],
            args.category_tree,
            args.output,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (
        ItemFeatureBuildError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
        duckdb.Error,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Status: {report['status']}")
    print(f"Complete snapshot features: {report['output']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
