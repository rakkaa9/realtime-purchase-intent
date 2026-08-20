"""Profile and validate the raw Retailrocket CSV files.

Run from the project root:

    python src/inspect_data.py --data-dir data/raw --output-dir outputs

The script uses DuckDB to scan the large CSV files without loading them all
into Python memory. It writes a machine-readable JSON report and a readable
Markdown report. Raw data is never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_COLUMNS: dict[str, list[str]] = {
    "events.csv": ["timestamp", "visitorid", "event", "itemid", "transactionid"],
    "item_properties_part1.csv": ["timestamp", "itemid", "property", "value"],
    "item_properties_part2.csv": ["timestamp", "itemid", "property", "value"],
    "category_tree.csv": ["categoryid", "parentid"],
}
EXPECTED_EVENTS = {"view", "addtocart", "transaction"}
MEANINGFUL_PROPERTIES = {"categoryid", "available"}


class DataValidationError(RuntimeError):
    """Raised when the raw files cannot be profiled safely."""


def _sql_string(value: str | Path) -> str:
    """Return a safely quoted DuckDB string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def _csv_scan(path: Path) -> str:
    return (
        "read_csv("
        f"{_sql_string(path.resolve().as_posix())}, "
        "header = true, all_varchar = true, auto_detect = true, "
        "sample_size = 20480, ignore_errors = false)"
    )


def _validate_header(path: Path, expected: list[str]) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            actual = next(reader)
        except StopIteration as exc:
            raise DataValidationError(f"{path.name} is empty.") from exc
    if actual != expected:
        raise DataValidationError(
            f"{path.name} header mismatch. Expected {expected}, got {actual}."
        )
    return actual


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


def _timestamp_ms_to_iso(value: int | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value / 1000, tz=UTC).isoformat()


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


def _elapsed(started_at: float) -> float:
    return round(time.perf_counter() - started_at, 3)


def _profile_events(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    top_n: int,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    connection.execute(f"CREATE OR REPLACE TEMP TABLE events_raw AS SELECT * FROM {_csv_scan(path)}")

    summary = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS row_count,
            COUNT(*) FILTER (WHERE timestamp IS NULL)::BIGINT AS null_timestamp,
            COUNT(*) FILTER (WHERE visitorid IS NULL)::BIGINT AS null_visitorid,
            COUNT(*) FILTER (WHERE event IS NULL)::BIGINT AS null_event,
            COUNT(*) FILTER (WHERE itemid IS NULL)::BIGINT AS null_itemid,
            COUNT(*) FILTER (WHERE transactionid IS NULL)::BIGINT AS null_transactionid,
            COUNT(*) FILTER (
                WHERE timestamp IS NOT NULL AND TRY_CAST(timestamp AS BIGINT) IS NULL
            )::BIGINT AS invalid_timestamp,
            COUNT(*) FILTER (
                WHERE visitorid IS NOT NULL AND TRY_CAST(visitorid AS BIGINT) IS NULL
            )::BIGINT AS invalid_visitorid,
            COUNT(*) FILTER (
                WHERE itemid IS NOT NULL AND TRY_CAST(itemid AS BIGINT) IS NULL
            )::BIGINT AS invalid_itemid,
            COUNT(DISTINCT TRY_CAST(visitorid AS BIGINT))::BIGINT AS unique_visitors,
            COUNT(DISTINCT TRY_CAST(itemid AS BIGINT))::BIGINT AS unique_items,
            MIN(TRY_CAST(timestamp AS BIGINT))::BIGINT AS min_timestamp_ms,
            MAX(TRY_CAST(timestamp AS BIGINT))::BIGINT AS max_timestamp_ms
        FROM events_raw
        """,
    )
    summary["min_time_utc"] = _timestamp_ms_to_iso(summary.get("min_timestamp_ms"))
    summary["max_time_utc"] = _timestamp_ms_to_iso(summary.get("max_timestamp_ms"))

    event_counts = _fetch_all_dicts(
        connection,
        """
        SELECT COALESCE(event, '<NULL>') AS event, COUNT(*)::BIGINT AS count
        FROM events_raw
        GROUP BY event
        ORDER BY count DESC, event
        """,
    )

    transaction_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*) FILTER (
                WHERE event = 'transaction' AND transactionid IS NULL
            )::BIGINT AS transaction_missing_id,
            COUNT(*) FILTER (
                WHERE event <> 'transaction' AND transactionid IS NOT NULL
            )::BIGINT AS non_transaction_with_id,
            COUNT(DISTINCT transactionid) FILTER (
                WHERE event = 'transaction' AND transactionid IS NOT NULL
            )::BIGINT AS unique_transaction_ids
        FROM events_raw
        """,
    )

    duplicate_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COALESCE(SUM(group_size - 1), 0)::BIGINT AS duplicate_rows,
            COUNT(*)::BIGINT AS duplicate_groups
        FROM (
            SELECT COUNT(*)::BIGINT AS group_size
            FROM events_raw
            GROUP BY timestamp, visitorid, event, itemid, transactionid
            HAVING COUNT(*) > 1
        ) duplicates
        """,
    )

    timestamp_checks = _fetch_one_dict(
        connection,
        """
        WITH grouped AS (
            SELECT
                visitorid,
                timestamp,
                COUNT(*)::BIGINT AS group_size,
                COUNT(DISTINCT event)::BIGINT AS distinct_events,
                MAX(CASE WHEN event = 'transaction' THEN 1 ELSE 0 END) AS has_transaction,
                MAX(CASE WHEN event IN ('view', 'addtocart') THEN 1 ELSE 0 END) AS has_trigger
            FROM events_raw
            WHERE visitorid IS NOT NULL AND timestamp IS NOT NULL
            GROUP BY visitorid, timestamp
            HAVING COUNT(*) > 1
        )
        SELECT
            COUNT(*)::BIGINT AS multi_event_groups,
            COALESCE(SUM(group_size), 0)::BIGINT AS rows_in_multi_event_groups,
            COUNT(*) FILTER (WHERE distinct_events > 1)::BIGINT AS mixed_event_groups,
            COUNT(*) FILTER (
                WHERE has_transaction = 1 AND has_trigger = 1
            )::BIGINT AS transaction_trigger_tie_groups
        FROM grouped
        """,
    )

    gap_metrics = _fetch_one_dict(
        connection,
        """
        WITH valid_events AS (
            SELECT
                TRY_CAST(visitorid AS BIGINT) AS visitorid,
                TRY_CAST(timestamp AS BIGINT) AS timestamp_ms
            FROM events_raw
            WHERE TRY_CAST(visitorid AS BIGINT) IS NOT NULL
              AND TRY_CAST(timestamp AS BIGINT) IS NOT NULL
        ), ordered AS (
            SELECT
                visitorid,
                timestamp_ms,
                timestamp_ms - LAG(timestamp_ms) OVER (
                    PARTITION BY visitorid ORDER BY timestamp_ms
                ) AS gap_ms
            FROM valid_events
        )
        SELECT
            COUNT(*) FILTER (WHERE gap_ms IS NOT NULL)::BIGINT AS gap_count,
            MIN(gap_ms) FILTER (WHERE gap_ms IS NOT NULL)::BIGINT AS min_gap_ms,
            MAX(gap_ms) FILTER (WHERE gap_ms IS NOT NULL)::BIGINT AS max_gap_ms,
            AVG(gap_ms) FILTER (WHERE gap_ms IS NOT NULL) AS mean_gap_ms,
            QUANTILE_CONT(gap_ms, 0.50) FILTER (WHERE gap_ms IS NOT NULL) AS p50_gap_ms,
            QUANTILE_CONT(gap_ms, 0.75) FILTER (WHERE gap_ms IS NOT NULL) AS p75_gap_ms,
            QUANTILE_CONT(gap_ms, 0.90) FILTER (WHERE gap_ms IS NOT NULL) AS p90_gap_ms,
            QUANTILE_CONT(gap_ms, 0.95) FILTER (WHERE gap_ms IS NOT NULL) AS p95_gap_ms,
            QUANTILE_CONT(gap_ms, 0.99) FILTER (WHERE gap_ms IS NOT NULL) AS p99_gap_ms,
            COUNT(*) FILTER (WHERE gap_ms = 0)::BIGINT AS gap_eq_0,
            COUNT(*) FILTER (WHERE gap_ms > 0 AND gap_ms <= 60000)::BIGINT AS gap_0_1m,
            COUNT(*) FILTER (WHERE gap_ms > 60000 AND gap_ms <= 300000)::BIGINT AS gap_1_5m,
            COUNT(*) FILTER (WHERE gap_ms > 300000 AND gap_ms <= 600000)::BIGINT AS gap_5_10m,
            COUNT(*) FILTER (WHERE gap_ms > 600000 AND gap_ms <= 900000)::BIGINT AS gap_10_15m,
            COUNT(*) FILTER (WHERE gap_ms > 900000 AND gap_ms <= 1800000)::BIGINT AS gap_15_30m,
            COUNT(*) FILTER (WHERE gap_ms > 1800000 AND gap_ms <= 3600000)::BIGINT AS gap_30_60m,
            COUNT(*) FILTER (WHERE gap_ms > 3600000 AND gap_ms <= 86400000)::BIGINT AS gap_1_24h,
            COUNT(*) FILTER (WHERE gap_ms > 86400000)::BIGINT AS gap_gt_24h,
            COUNT(DISTINCT visitorid)::BIGINT
                + COUNT(*) FILTER (WHERE gap_ms > 600000)::BIGINT AS sessions_10m,
            COUNT(DISTINCT visitorid)::BIGINT
                + COUNT(*) FILTER (WHERE gap_ms > 900000)::BIGINT AS sessions_15m,
            COUNT(DISTINCT visitorid)::BIGINT
                + COUNT(*) FILTER (WHERE gap_ms > 1800000)::BIGINT AS sessions_30m
        FROM ordered
        """,
    )

    top_visitors = _fetch_all_dicts(
        connection,
        f"""
        SELECT
            TRY_CAST(visitorid AS BIGINT) AS visitorid,
            COUNT(*)::BIGINT AS total_events,
            COUNT(*) FILTER (WHERE event = 'view')::BIGINT AS views,
            COUNT(*) FILTER (WHERE event = 'addtocart')::BIGINT AS addtocarts,
            COUNT(*) FILTER (WHERE event = 'transaction')::BIGINT AS transactions,
            COUNT(DISTINCT TRY_CAST(itemid AS BIGINT))::BIGINT AS unique_items
        FROM events_raw
        WHERE TRY_CAST(visitorid AS BIGINT) IS NOT NULL
        GROUP BY TRY_CAST(visitorid AS BIGINT)
        ORDER BY total_events DESC, visitorid
        LIMIT {int(top_n)}
        """,
    )

    top_items = _fetch_all_dicts(
        connection,
        f"""
        SELECT
            TRY_CAST(itemid AS BIGINT) AS itemid,
            COUNT(*)::BIGINT AS total_events,
            COUNT(*) FILTER (WHERE event = 'view')::BIGINT AS views,
            COUNT(*) FILTER (WHERE event = 'addtocart')::BIGINT AS addtocarts,
            COUNT(*) FILTER (WHERE event = 'transaction')::BIGINT AS transactions,
            COUNT(DISTINCT TRY_CAST(visitorid AS BIGINT))::BIGINT AS unique_visitors
        FROM events_raw
        WHERE TRY_CAST(itemid AS BIGINT) IS NOT NULL
        GROUP BY TRY_CAST(itemid AS BIGINT)
        ORDER BY total_events DESC, itemid
        LIMIT {int(top_n)}
        """,
    )

    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / 1024**2, 3),
        "columns": EXPECTED_COLUMNS[path.name],
        "summary": summary,
        "event_counts": event_counts,
        "transaction_checks": transaction_checks,
        "duplicate_checks": duplicate_checks,
        "same_timestamp_checks": timestamp_checks,
        "time_gap_analysis": gap_metrics,
        "top_visitors": top_visitors,
        "top_items": top_items,
        "elapsed_seconds": _elapsed(started_at),
    }


def _profile_properties(
    connection: duckdb.DuckDBPyConnection,
    paths: list[Path],
    top_n: int,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE properties_raw AS "
        f"SELECT *, {_sql_string(paths[0].name)} AS source_file FROM {_csv_scan(paths[0])} "
        "UNION ALL "
        f"SELECT *, {_sql_string(paths[1].name)} AS source_file FROM {_csv_scan(paths[1])}"
    )

    summary = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS row_count,
            COUNT(*) FILTER (WHERE timestamp IS NULL)::BIGINT AS null_timestamp,
            COUNT(*) FILTER (WHERE itemid IS NULL)::BIGINT AS null_itemid,
            COUNT(*) FILTER (WHERE property IS NULL)::BIGINT AS null_property,
            COUNT(*) FILTER (WHERE value IS NULL)::BIGINT AS null_value,
            COUNT(*) FILTER (
                WHERE timestamp IS NOT NULL AND TRY_CAST(timestamp AS BIGINT) IS NULL
            )::BIGINT AS invalid_timestamp,
            COUNT(*) FILTER (
                WHERE itemid IS NOT NULL AND TRY_CAST(itemid AS BIGINT) IS NULL
            )::BIGINT AS invalid_itemid,
            COUNT(DISTINCT TRY_CAST(itemid AS BIGINT))::BIGINT AS unique_items,
            COUNT(DISTINCT property)::BIGINT AS unique_properties,
            MIN(TRY_CAST(timestamp AS BIGINT))::BIGINT AS min_timestamp_ms,
            MAX(TRY_CAST(timestamp AS BIGINT))::BIGINT AS max_timestamp_ms
        FROM properties_raw
        """,
    )
    summary["min_time_utc"] = _timestamp_ms_to_iso(summary.get("min_timestamp_ms"))
    summary["max_time_utc"] = _timestamp_ms_to_iso(summary.get("max_timestamp_ms"))

    file_counts = _fetch_all_dicts(
        connection,
        """
        SELECT source_file, COUNT(*)::BIGINT AS row_count
        FROM properties_raw
        GROUP BY source_file
        ORDER BY source_file
        """,
    )

    property_counts = _fetch_all_dicts(
        connection,
        f"""
        SELECT COALESCE(property, '<NULL>') AS property, COUNT(*)::BIGINT AS row_count,
               COUNT(DISTINCT TRY_CAST(itemid AS BIGINT))::BIGINT AS unique_items
        FROM properties_raw
        GROUP BY property
        ORDER BY row_count DESC, property
        LIMIT {int(top_n)}
        """,
    )

    meaningful_stats = _fetch_all_dicts(
        connection,
        """
        WITH item_property AS (
            SELECT
                property,
                TRY_CAST(itemid AS BIGINT) AS itemid,
                COUNT(*)::BIGINT AS record_count,
                COUNT(DISTINCT value)::BIGINT AS distinct_values
            FROM properties_raw
            WHERE property IN ('categoryid', 'available')
              AND TRY_CAST(itemid AS BIGINT) IS NOT NULL
            GROUP BY property, TRY_CAST(itemid AS BIGINT)
        )
        SELECT
            property,
            SUM(record_count)::BIGINT AS row_count,
            COUNT(*)::BIGINT AS unique_items,
            COUNT(*) FILTER (WHERE distinct_values > 1)::BIGINT AS items_with_value_changes
        FROM item_property
        GROUP BY property
        ORDER BY property
        """,
    )

    duplicate_checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COALESCE(SUM(group_size - 1), 0)::BIGINT AS duplicate_rows,
            COUNT(*)::BIGINT AS duplicate_groups
        FROM (
            SELECT COUNT(*)::BIGINT AS group_size
            FROM properties_raw
            GROUP BY timestamp, itemid, property, value
            HAVING COUNT(*) > 1
        ) duplicates
        """,
    )

    conflict_checks = _fetch_one_dict(
        connection,
        """
        SELECT COUNT(*)::BIGINT AS conflicting_item_property_timestamps
        FROM (
            SELECT itemid, property, timestamp
            FROM properties_raw
            GROUP BY itemid, property, timestamp
            HAVING COUNT(DISTINCT value) > 1
        ) conflicts
        """,
    )

    coverage = _fetch_one_dict(
        connection,
        """
        WITH event_items AS (
            SELECT DISTINCT TRY_CAST(itemid AS BIGINT) AS itemid
            FROM events_raw
            WHERE TRY_CAST(itemid AS BIGINT) IS NOT NULL
        ), any_property AS (
            SELECT DISTINCT TRY_CAST(itemid AS BIGINT) AS itemid
            FROM properties_raw
            WHERE TRY_CAST(itemid AS BIGINT) IS NOT NULL
        ), category_property AS (
            SELECT DISTINCT TRY_CAST(itemid AS BIGINT) AS itemid
            FROM properties_raw
            WHERE property = 'categoryid' AND TRY_CAST(itemid AS BIGINT) IS NOT NULL
        ), available_property AS (
            SELECT DISTINCT TRY_CAST(itemid AS BIGINT) AS itemid
            FROM properties_raw
            WHERE property = 'available' AND TRY_CAST(itemid AS BIGINT) IS NOT NULL
        )
        SELECT
            (SELECT COUNT(*) FROM event_items)::BIGINT AS event_items,
            (SELECT COUNT(*) FROM event_items JOIN any_property USING (itemid))::BIGINT
                AS event_items_with_any_property,
            (SELECT COUNT(*) FROM event_items JOIN category_property USING (itemid))::BIGINT
                AS event_items_with_category,
            (SELECT COUNT(*) FROM event_items JOIN available_property USING (itemid))::BIGINT
                AS event_items_with_available
        """,
    )

    return {
        "files": [
            {"file": path.name, "size_mb": round(path.stat().st_size / 1024**2, 3)}
            for path in paths
        ],
        "columns": EXPECTED_COLUMNS[paths[0].name],
        "file_row_counts": file_counts,
        "summary": summary,
        "top_properties": property_counts,
        "meaningful_properties": meaningful_stats,
        "duplicate_checks": duplicate_checks,
        "conflict_checks": conflict_checks,
        "event_item_coverage": coverage,
        "elapsed_seconds": _elapsed(started_at),
    }


def _find_cycles(parent_by_category: dict[int, int]) -> list[list[int]]:
    completed: set[int] = set()
    cycles: set[tuple[int, ...]] = set()
    for start in parent_by_category:
        path: list[int] = []
        positions: dict[int, int] = {}
        node = start
        while node in parent_by_category and node not in completed:
            if node in positions:
                cycle = path[positions[node] :]
                smallest_index = cycle.index(min(cycle))
                canonical = tuple(cycle[smallest_index:] + cycle[:smallest_index])
                cycles.add(canonical)
                break
            positions[node] = len(path)
            path.append(node)
            node = parent_by_category[node]
        completed.update(path)
    return [list(cycle) for cycle in sorted(cycles)]


def _profile_category_tree(path: Path) -> dict[str, Any]:
    started_at = time.perf_counter()
    rows: list[tuple[str | None, str | None]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            category = row.get("categoryid")
            parent = row.get("parentid")
            rows.append((category or None, parent or None))

    duplicate_rows = sum(count - 1 for count in Counter(rows).values() if count > 1)
    parsed_rows: list[tuple[int, int | None]] = []
    invalid_categoryids = 0
    invalid_parentids = 0
    for category_raw, parent_raw in rows:
        try:
            category = int(category_raw) if category_raw is not None else None
        except ValueError:
            category = None
        if category is None:
            invalid_categoryids += 1
            continue
        if parent_raw is None:
            parent = None
        else:
            try:
                parent = int(parent_raw)
            except ValueError:
                invalid_parentids += 1
                parent = None
        parsed_rows.append((category, parent))

    category_counts = Counter(category for category, _ in parsed_rows)
    duplicate_categoryids = sum(count - 1 for count in category_counts.values() if count > 1)
    category_ids = set(category_counts)
    parent_ids = {parent for _, parent in parsed_rows if parent is not None}
    missing_parent_ids = sorted(parent_ids - category_ids)

    parent_by_category: dict[int, int] = {}
    for category, parent in parsed_rows:
        if parent is not None and category not in parent_by_category:
            parent_by_category[category] = parent
    cycles = _find_cycles(parent_by_category)

    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / 1024**2, 3),
        "columns": EXPECTED_COLUMNS[path.name],
        "row_count": len(rows),
        "unique_categories": len(category_ids),
        "root_categories": sum(parent is None for _, parent in parsed_rows),
        "duplicate_rows": duplicate_rows,
        "duplicate_categoryids": duplicate_categoryids,
        "invalid_categoryids": invalid_categoryids,
        "invalid_parentids": invalid_parentids,
        "missing_parent_ids_count": len(missing_parent_ids),
        "missing_parent_ids_sample": missing_parent_ids[:20],
        "self_loops": [cycle[0] for cycle in cycles if len(cycle) == 1],
        "cycles_sample": [cycle for cycle in cycles if len(cycle) > 1][:20],
        "elapsed_seconds": _elapsed(started_at),
    }


def _build_issues(profile: dict[str, Any]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []

    def add(code: str, severity: str, message: str, value: Any) -> None:
        issues.append({"code": code, "severity": severity, "message": message, "value": value})

    events = profile["events"]
    event_names = {row["event"] for row in events["event_counts"] if row["event"] != "<NULL>"}
    unexpected = sorted(event_names - EXPECTED_EVENTS)
    if unexpected:
        add("EVENT_UNEXPECTED_TYPES", "ERROR", "Unexpected event types were found.", unexpected)
    for field in ("null_timestamp", "null_visitorid", "null_event", "null_itemid"):
        if events["summary"].get(field, 0):
            add(
                f"EVENT_{field.upper()}",
                "ERROR",
                f"Required event field is missing: {field.removeprefix('null_')}.",
                events["summary"][field],
            )
    for field in ("invalid_timestamp", "invalid_visitorid", "invalid_itemid"):
        if events["summary"].get(field, 0):
            add(f"EVENT_{field.upper()}", "ERROR", f"Invalid event field: {field}.", events["summary"][field])
    if events["duplicate_checks"]["duplicate_rows"]:
        add(
            "EVENT_DUPLICATES",
            "WARN",
            "Completely duplicated event rows were found; removal policy is needed in module 2.",
            events["duplicate_checks"],
        )
    if events["same_timestamp_checks"]["transaction_trigger_tie_groups"]:
        add(
            "EVENT_TIMESTAMP_TIES",
            "WARN",
            "Transactions and prediction-trigger events share user timestamps; ordering needs an explicit rule.",
            events["same_timestamp_checks"]["transaction_trigger_tie_groups"],
        )
    for key in ("transaction_missing_id", "non_transaction_with_id"):
        if events["transaction_checks"].get(key, 0):
            add(f"EVENT_{key.upper()}", "WARN", f"Transaction consistency issue: {key}.", events["transaction_checks"][key])

    properties = profile["item_properties"]
    for field in ("null_timestamp", "null_itemid", "null_property", "null_value"):
        if properties["summary"].get(field, 0):
            add(
                f"PROPERTY_{field.upper()}",
                "ERROR",
                f"Required property field is missing: {field.removeprefix('null_')}.",
                properties["summary"][field],
            )
    for field in ("invalid_timestamp", "invalid_itemid"):
        if properties["summary"].get(field, 0):
            add(f"PROPERTY_{field.upper()}", "ERROR", f"Invalid property field: {field}.", properties["summary"][field])
    if properties["duplicate_checks"]["duplicate_rows"]:
        add(
            "PROPERTY_DUPLICATES",
            "WARN",
            "Completely duplicated property rows were found.",
            properties["duplicate_checks"],
        )
    if properties["conflict_checks"]["conflicting_item_property_timestamps"]:
        add(
            "PROPERTY_TIMESTAMP_CONFLICTS",
            "ERROR",
            "The same item/property/timestamp has multiple values; as-of joins would be ambiguous.",
            properties["conflict_checks"]["conflicting_item_property_timestamps"],
        )
    meaningful_found = {row["property"] for row in properties["meaningful_properties"]}
    missing_meaningful = sorted(MEANINGFUL_PROPERTIES - meaningful_found)
    if missing_meaningful:
        add("PROPERTY_MISSING_MEANINGFUL", "ERROR", "Required meaningful properties are missing.", missing_meaningful)

    tree = profile["category_tree"]
    if tree["duplicate_categoryids"]:
        add("CATEGORY_DUPLICATE_IDS", "ERROR", "categoryid must be unique.", tree["duplicate_categoryids"])
    if tree["invalid_categoryids"] or tree["invalid_parentids"]:
        add(
            "CATEGORY_INVALID_IDS",
            "ERROR",
            "Invalid category or parent identifiers were found.",
            {"category": tree["invalid_categoryids"], "parent": tree["invalid_parentids"]},
        )
    if tree["self_loops"] or tree["cycles_sample"]:
        add(
            "CATEGORY_CYCLES",
            "ERROR",
            "The category tree contains a self-loop or cycle.",
            {"self_loops": tree["self_loops"], "cycles": tree["cycles_sample"]},
        )
    if tree["missing_parent_ids_count"]:
        add(
            "CATEGORY_MISSING_PARENTS",
            "WARN",
            "Some parent categories are not defined in the tree.",
            tree["missing_parent_ids_count"],
        )
    return issues


def build_profile(
    data_dir: Path,
    *,
    memory_limit: str = "4GB",
    threads: int | None = None,
    top_n: int = 15,
    temp_dir: Path | None = None,
) -> dict[str, Any]:
    """Build and return the complete raw-data profile."""
    data_dir = data_dir.resolve()
    if not re.fullmatch(r"[1-9][0-9]*(?:MB|GB)", memory_limit.upper()):
        raise ValueError("memory_limit must look like '512MB' or '4GB'.")
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    paths = {name: data_dir / name for name in EXPECTED_COLUMNS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing raw files:\n" + "\n".join(f"  - {item}" for item in missing))
    for name, path in paths.items():
        _validate_header(path, EXPECTED_COLUMNS[name])

    if threads is None:
        threads = max(1, min(8, os.cpu_count() or 1))
    if threads < 1:
        raise ValueError("threads must be at least 1.")
    if temp_dir is None:
        temp_dir = data_dir.parent / "interim" / "duckdb_temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    started_at = time.perf_counter()
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"SET memory_limit = {_sql_string(memory_limit.upper())}")
        connection.execute(f"SET threads = {int(threads)}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET temp_directory = {_sql_string(temp_dir.resolve().as_posix())}")

        print("[1/3] Profiling events.csv ...", flush=True)
        events = _profile_events(connection, paths["events.csv"], top_n)
        print(f"      done in {events['elapsed_seconds']:.1f}s", flush=True)

        print("[2/3] Profiling item property files ...", flush=True)
        properties = _profile_properties(
            connection,
            [paths["item_properties_part1.csv"], paths["item_properties_part2.csv"]],
            top_n,
        )
        print(f"      done in {properties['elapsed_seconds']:.1f}s", flush=True)

        print("[3/3] Profiling category_tree.csv ...", flush=True)
        tree = _profile_category_tree(paths["category_tree.csv"])
        print(f"      done in {tree['elapsed_seconds']:.1f}s", flush=True)
    finally:
        connection.close()

    profile: dict[str, Any] = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "data_directory": str(data_dir),
        "runtime": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "platform": platform.platform(),
        },
        "settings": {
            "memory_limit": memory_limit.upper(),
            "threads": threads,
            "top_n": top_n,
            "temp_directory": str(temp_dir.resolve()),
        },
        "events": events,
        "item_properties": properties,
        "category_tree": tree,
        "elapsed_seconds": _elapsed(started_at),
    }
    profile["issues"] = _build_issues(profile)
    severities = {issue["severity"] for issue in profile["issues"]}
    profile["overall_status"] = (
        "ERROR" if "ERROR" in severities else "PASS_WITH_WARNINGS" if "WARN" in severities else "PASS"
    )
    profile["blocking_issue_count"] = sum(issue["severity"] == "ERROR" for issue in profile["issues"])
    profile["warning_count"] = sum(issue["severity"] == "WARN" for issue in profile["issues"])
    return _json_safe(profile)


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.3f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(_fmt(cell) for cell in row) + " |" for row in rows]
    return "\n".join([head, separator, *body])


def render_markdown(profile: dict[str, Any]) -> str:
    events = profile["events"]
    properties = profile["item_properties"]
    tree = profile["category_tree"]
    event_summary = events["summary"]
    prop_summary = properties["summary"]
    coverage = properties["event_item_coverage"]

    issues_rows = [
        [issue["severity"], f"`{issue['code']}`", issue["message"], json.dumps(issue["value"], ensure_ascii=False)]
        for issue in profile["issues"]
    ] or [["PASS", "—", "No blocking errors or warnings were detected.", "—"]]

    gap = events["time_gap_analysis"]
    gap_rows = [
        ["0 ms", gap["gap_eq_0"]],
        ["(0, 1 min]", gap["gap_0_1m"]],
        ["(1, 5 min]", gap["gap_1_5m"]],
        ["(5, 10 min]", gap["gap_5_10m"]],
        ["(10, 15 min]", gap["gap_10_15m"]],
        ["(15, 30 min]", gap["gap_15_30m"]],
        ["(30, 60 min]", gap["gap_30_60m"]],
        ["(1 h, 24 h]", gap["gap_1_24h"]],
        ["> 24 h", gap["gap_gt_24h"]],
    ]

    coverage_rows: list[list[Any]] = []
    denominator = coverage.get("event_items") or 0
    for label, key in (
        ("Any property", "event_items_with_any_property"),
        ("categoryid", "event_items_with_category"),
        ("available", "event_items_with_available"),
    ):
        count = coverage.get(key, 0)
        ratio = count / denominator if denominator else None
        coverage_rows.append([label, count, f"{ratio:.2%}" if ratio is not None else "—"])

    conclusion = (
        "存在阻断项，进入模块 2 前必须先解决 ERROR。"
        if profile["blocking_issue_count"]
        else "未发现阻断后续处理的错误；WARN 项需要在模块 2 明确处理规则。"
    )

    return f"""# Retailrocket 原始数据质量报告

生成时间（UTC）：{profile['generated_at_utc']}

总体状态：**{profile['overall_status']}**  
阻断项：{profile['blocking_issue_count']}  
警告项：{profile['warning_count']}  
总运行时间：{_fmt(profile['elapsed_seconds'])} 秒

## 1. 结论

{conclusion}

本报告只检查原始数据能否支持后续清洗、会话、快照和标签构造。尚未生成模型样本或购买标签。

## 2. 问题清单

{_table(['级别', '代码', '说明', '数值'], issues_rows)}

## 3. 事件数据

- 文件：`{events['file']}`（{_fmt(events['size_mb'])} MB）
- 行数：{_fmt(event_summary['row_count'])}
- 用户数：{_fmt(event_summary['unique_visitors'])}
- 商品数：{_fmt(event_summary['unique_items'])}
- 时间范围：{event_summary['min_time_utc']} 至 {event_summary['max_time_utc']}
- 完全重复行：{_fmt(events['duplicate_checks']['duplicate_rows'])}
- 用户同时间戳多事件组：{_fmt(events['same_timestamp_checks']['multi_event_groups'])}
- 交易与预测事件同时间戳组：{_fmt(events['same_timestamp_checks']['transaction_trigger_tie_groups'])}

### 事件数量

{_table(['事件', '数量'], [[row['event'], row['count']] for row in events['event_counts']])}

### 用户相邻行为间隔

{_table(['区间', '数量'], gap_rows)}

| 会话阈值 | 估计会话数 |
| --- | ---: |
| 10 分钟 | {_fmt(gap['sessions_10m'])} |
| 15 分钟 | {_fmt(gap['sessions_15m'])} |
| 30 分钟 | {_fmt(gap['sessions_30m'])} |

间隔分位数（毫秒）：P50={_fmt(gap['p50_gap_ms'])}，P75={_fmt(gap['p75_gap_ms'])}，P90={_fmt(gap['p90_gap_ms'])}，P95={_fmt(gap['p95_gap_ms'])}，P99={_fmt(gap['p99_gap_ms'])}。

### 事件最多的用户

{_table(['visitorid', '总事件', '浏览', '加购', '交易', '商品数'], [[row['visitorid'], row['total_events'], row['views'], row['addtocarts'], row['transactions'], row['unique_items']] for row in events['top_visitors']])}

### 事件最多的商品

{_table(['itemid', '总事件', '浏览', '加购', '交易', '用户数'], [[row['itemid'], row['total_events'], row['views'], row['addtocarts'], row['transactions'], row['unique_visitors']] for row in events['top_items']])}

## 4. 商品属性

- 合计行数：{_fmt(prop_summary['row_count'])}
- 商品数：{_fmt(prop_summary['unique_items'])}
- 属性数：{_fmt(prop_summary['unique_properties'])}
- 时间范围：{prop_summary['min_time_utc']} 至 {prop_summary['max_time_utc']}
- 完全重复行：{_fmt(properties['duplicate_checks']['duplicate_rows'])}
- 同商品/属性/时间戳多值冲突：{_fmt(properties['conflict_checks']['conflicting_item_property_timestamps'])}

### 主要属性

{_table(['属性', '记录数', '商品数'], [[row['property'], row['row_count'], row['unique_items']] for row in properties['top_properties']])}

### 可解释属性变化

{_table(['属性', '记录数', '商品数', '发生变化的商品数'], [[row['property'], row['row_count'], row['unique_items'], row['items_with_value_changes']] for row in properties['meaningful_properties']])}

### 事件商品的属性覆盖

事件中商品总数：{_fmt(denominator)}

{_table(['属性范围', '覆盖商品数', '覆盖率'], coverage_rows)}

## 5. 品类树

- 行数：{_fmt(tree['row_count'])}
- 唯一品类：{_fmt(tree['unique_categories'])}
- 根品类：{_fmt(tree['root_categories'])}
- 重复 categoryid：{_fmt(tree['duplicate_categoryids'])}
- 缺失父节点：{_fmt(tree['missing_parent_ids_count'])}
- 自环：{tree['self_loops'] or '无'}
- 其他环：{tree['cycles_sample'] or '无'}

## 6. 运行环境

- Python：{profile['runtime']['python']}
- DuckDB：{profile['runtime']['duckdb']}
- 系统：{profile['runtime']['platform']}
- 内存上限：{profile['settings']['memory_limit']}
- 线程数：{profile['settings']['threads']}
"""


def write_profile(profile: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "data_profile.json"
    markdown_path = output_dir / "data_profile.md"
    json_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(profile), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--memory-limit", default="4GB", help="DuckDB memory limit, e.g. 2GB.")
    parser.add_argument("--threads", type=int, default=None, help="DuckDB threads; default uses up to 8.")
    parser.add_argument("--top-n", type=int, default=15, help="Number of top users/items/properties.")
    parser.add_argument("--temp-dir", type=Path, default=None, help="DuckDB spill directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        profile = build_profile(
            args.data_dir,
            memory_limit=args.memory_limit,
            threads=args.threads,
            top_n=args.top_n,
            temp_dir=args.temp_dir,
        )
        json_path, markdown_path = write_profile(profile, args.output_dir.resolve())
    except (DataValidationError, FileNotFoundError, ValueError, duckdb.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Overall status: {profile['overall_status']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 1 if profile["blocking_issue_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
