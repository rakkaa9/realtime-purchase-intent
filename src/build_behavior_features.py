"""Build leakage-safe real-time behavioral features for prediction snapshots.

Run after modules 2 and 3:

    python src/build_behavior_features.py

The output contains identifiers, event-time metadata, and X columns only. It
does not copy labels or future-purchase audit fields from module 3.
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


EVENT_REQUIRED_COLUMNS = {
    "event_id",
    "timestamp_ms",
    "event_time_utc",
    "visitorid",
    "event",
    "itemid",
    "session_number",
    "session_id",
    "session_start_timestamp_ms",
    "milliseconds_since_session_start",
    "same_timestamp_event_count",
    "is_prediction_eligible",
}
SNAPSHOT_REQUIRED_COLUMNS = {
    "snapshot_id",
    "source_event_id",
    "timestamp_ms",
    "event_time_utc",
    "visitorid",
    "itemid",
    "event",
    "session_number",
    "session_id",
    "session_start_timestamp_ms",
    "milliseconds_since_session_start",
    "same_timestamp_event_count",
}
IDENTIFIER_COLUMNS = [
    "snapshot_id",
    "source_event_id",
    "timestamp_ms",
    "event_time_utc",
    "visitorid",
    "itemid",
    "session_number",
    "session_id",
]
FEATURE_COLUMNS = [
    "current_event_is_addtocart",
    "event_hour_utc",
    "event_day_of_week_utc",
    "same_timestamp_event_count",
    "session_elapsed_seconds",
    "seconds_since_previous_user_event",
    "seconds_since_previous_session_event",
    "seconds_since_previous_user_item_event",
    "seconds_since_previous_session_item_event",
    "session_prior_event_count",
    "session_prior_view_count",
    "session_prior_addtocart_count",
    "session_prior_transaction_count",
    "session_prior_trigger_count",
    "session_trigger_index",
    "session_item_prior_event_count",
    "session_item_prior_view_count",
    "session_item_prior_addtocart_count",
    "session_item_prior_trigger_count",
    "session_item_trigger_index",
    "user_prior_event_count",
    "user_prior_view_count",
    "user_prior_addtocart_count",
    "user_prior_transaction_count",
    "user_prior_trigger_count",
    "user_trigger_index",
    "user_item_prior_event_count",
    "user_item_prior_view_count",
    "user_item_prior_addtocart_count",
    "user_item_prior_transaction_count",
    "user_item_prior_trigger_count",
    "user_item_trigger_index",
    "item_prior_event_count",
    "item_prior_view_count",
    "item_prior_addtocart_count",
    "item_prior_transaction_count",
    "item_prior_trigger_count",
    "is_user_first_seen",
    "is_user_item_first_seen",
    "is_item_first_seen",
    "session_has_prior_addtocart",
    "session_item_has_prior_addtocart",
    "user_item_was_purchased_before",
    "user_prior_purchase_rate",
    "user_item_prior_purchase_rate",
    "item_prior_purchase_rate",
]
FORBIDDEN_OUTPUT_FRAGMENTS = (
    "label_",
    "next_purchase",
    "is_observed_",
    "milliseconds_to_next_purchase",
)


class FeatureBuildError(RuntimeError):
    """Raised when behavioral features cannot be built safely."""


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


def _columns(connection: duckdb.DuckDBPyConnection, relation: str) -> list[str]:
    return [row[0] for row in connection.execute(f"DESCRIBE {relation}").fetchall()]


def _validate_schemas(connection: duckdb.DuckDBPyConnection) -> dict[str, list[str]]:
    event_columns = _columns(connection, "events_sessionized")
    snapshot_columns = _columns(connection, "snapshots_labeled")
    missing_events = sorted(EVENT_REQUIRED_COLUMNS - set(event_columns))
    missing_snapshots = sorted(SNAPSHOT_REQUIRED_COLUMNS - set(snapshot_columns))
    if missing_events or missing_snapshots:
        raise FeatureBuildError(
            "Input schema mismatch: "
            + json.dumps(
                {
                    "missing_event_columns": missing_events,
                    "missing_snapshot_columns": missing_snapshots,
                },
                ensure_ascii=False,
            )
        )
    return {"event_columns": event_columns, "snapshot_columns": snapshot_columns}


def _validate_sources(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    checks = _fetch_one_dict(
        connection,
        """
        SELECT
            (SELECT COUNT(*) FROM events_sessionized)::BIGINT AS event_count,
            (SELECT COUNT(DISTINCT event_id) FROM events_sessionized)::BIGINT
                AS unique_event_ids,
            (SELECT COUNT(*) FROM snapshots_labeled)::BIGINT AS snapshot_count,
            (SELECT COUNT(DISTINCT snapshot_id) FROM snapshots_labeled)::BIGINT
                AS unique_snapshot_ids,
            (SELECT COUNT(DISTINCT source_event_id) FROM snapshots_labeled)::BIGINT
                AS unique_source_event_ids,
            (SELECT COUNT(*)
             FROM snapshots_labeled AS snapshot
             LEFT JOIN events_sessionized AS event
               ON event.event_id = snapshot.source_event_id
             WHERE event.event_id IS NULL)::BIGINT AS snapshots_without_source_event,
            (SELECT COUNT(*)
             FROM snapshots_labeled AS snapshot
             JOIN events_sessionized AS event
               ON event.event_id = snapshot.source_event_id
             WHERE NOT event.is_prediction_eligible)::BIGINT AS ineligible_snapshot_sources,
            (SELECT COUNT(*)
             FROM snapshots_labeled
             WHERE event NOT IN ('view', 'addtocart'))::BIGINT AS invalid_snapshot_events
        """,
    )
    invalid = {
        key: checks[key]
        for key in (
            "snapshots_without_source_event",
            "ineligible_snapshot_sources",
            "invalid_snapshot_events",
        )
        if checks.get(key, 0)
    }
    if checks["event_count"] != checks["unique_event_ids"]:
        invalid["duplicate_event_ids"] = checks["event_count"] - checks["unique_event_ids"]
    if checks["snapshot_count"] != checks["unique_snapshot_ids"]:
        invalid["duplicate_snapshot_ids"] = (
            checks["snapshot_count"] - checks["unique_snapshot_ids"]
        )
    if checks["snapshot_count"] != checks["unique_source_event_ids"]:
        invalid["duplicate_snapshot_source_events"] = (
            checks["snapshot_count"] - checks["unique_source_event_ids"]
        )
    if invalid:
        raise FeatureBuildError(
            "Module 2/3 inputs failed validation: "
            + json.dumps(invalid, ensure_ascii=False)
        )
    return checks


def _build_history_tables(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE user_time_counts AS
        SELECT
            visitorid,
            session_number,
            timestamp_ms,
            COUNT(*)::BIGINT AS event_count,
            COUNT(*) FILTER (WHERE event = 'view')::BIGINT AS view_count,
            COUNT(*) FILTER (WHERE event = 'addtocart')::BIGINT AS addtocart_count,
            COUNT(*) FILTER (WHERE event = 'transaction')::BIGINT AS transaction_count,
            COUNT(*) FILTER (WHERE event IN ('view', 'addtocart'))::BIGINT AS trigger_count
        FROM events_sessionized
        GROUP BY visitorid, session_number, timestamp_ms
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE user_time_history AS
        SELECT
            *,
            LAG(timestamp_ms) OVER (
                PARTITION BY visitorid ORDER BY timestamp_ms
            )::BIGINT AS previous_user_timestamp_ms,
            LAG(timestamp_ms) OVER (
                PARTITION BY visitorid, session_number ORDER BY timestamp_ms
            )::BIGINT AS previous_session_timestamp_ms,
            SUM(event_count) OVER user_prior AS user_prior_event_count,
            SUM(view_count) OVER user_prior AS user_prior_view_count,
            SUM(addtocart_count) OVER user_prior AS user_prior_addtocart_count,
            SUM(transaction_count) OVER user_prior AS user_prior_transaction_count,
            SUM(trigger_count) OVER user_prior AS user_prior_trigger_count,
            SUM(event_count) OVER session_prior AS session_prior_event_count,
            SUM(view_count) OVER session_prior AS session_prior_view_count,
            SUM(addtocart_count) OVER session_prior AS session_prior_addtocart_count,
            SUM(transaction_count) OVER session_prior AS session_prior_transaction_count,
            SUM(trigger_count) OVER session_prior AS session_prior_trigger_count
        FROM user_time_counts
        WINDOW
            user_prior AS (
                PARTITION BY visitorid ORDER BY timestamp_ms
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            session_prior AS (
                PARTITION BY visitorid, session_number ORDER BY timestamp_ms
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            )
        """
    )

    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE user_item_time_counts AS
        SELECT
            visitorid,
            itemid,
            session_number,
            timestamp_ms,
            COUNT(*)::BIGINT AS event_count,
            COUNT(*) FILTER (WHERE event = 'view')::BIGINT AS view_count,
            COUNT(*) FILTER (WHERE event = 'addtocart')::BIGINT AS addtocart_count,
            COUNT(*) FILTER (WHERE event = 'transaction')::BIGINT AS transaction_count,
            COUNT(*) FILTER (WHERE event IN ('view', 'addtocart'))::BIGINT AS trigger_count
        FROM events_sessionized
        GROUP BY visitorid, itemid, session_number, timestamp_ms
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE user_item_time_history AS
        SELECT
            *,
            LAG(timestamp_ms) OVER (
                PARTITION BY visitorid, itemid ORDER BY timestamp_ms
            )::BIGINT AS previous_user_item_timestamp_ms,
            LAG(timestamp_ms) OVER (
                PARTITION BY visitorid, session_number, itemid ORDER BY timestamp_ms
            )::BIGINT AS previous_session_item_timestamp_ms,
            SUM(event_count) OVER user_item_prior AS user_item_prior_event_count,
            SUM(view_count) OVER user_item_prior AS user_item_prior_view_count,
            SUM(addtocart_count) OVER user_item_prior AS user_item_prior_addtocart_count,
            SUM(transaction_count) OVER user_item_prior AS user_item_prior_transaction_count,
            SUM(trigger_count) OVER user_item_prior AS user_item_prior_trigger_count,
            SUM(event_count) OVER session_item_prior AS session_item_prior_event_count,
            SUM(view_count) OVER session_item_prior AS session_item_prior_view_count,
            SUM(addtocart_count) OVER session_item_prior AS session_item_prior_addtocart_count,
            SUM(transaction_count) OVER session_item_prior
                AS session_item_prior_transaction_count,
            SUM(trigger_count) OVER session_item_prior AS session_item_prior_trigger_count
        FROM user_item_time_counts
        WINDOW
            user_item_prior AS (
                PARTITION BY visitorid, itemid ORDER BY timestamp_ms
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            session_item_prior AS (
                PARTITION BY visitorid, session_number, itemid ORDER BY timestamp_ms
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            )
        """
    )

    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE item_time_counts AS
        SELECT
            itemid,
            timestamp_ms,
            COUNT(*)::BIGINT AS event_count,
            COUNT(*) FILTER (WHERE event = 'view')::BIGINT AS view_count,
            COUNT(*) FILTER (WHERE event = 'addtocart')::BIGINT AS addtocart_count,
            COUNT(*) FILTER (WHERE event = 'transaction')::BIGINT AS transaction_count,
            COUNT(*) FILTER (WHERE event IN ('view', 'addtocart'))::BIGINT AS trigger_count
        FROM events_sessionized
        GROUP BY itemid, timestamp_ms
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE item_time_history AS
        SELECT
            *,
            SUM(event_count) OVER item_prior AS item_prior_event_count,
            SUM(view_count) OVER item_prior AS item_prior_view_count,
            SUM(addtocart_count) OVER item_prior AS item_prior_addtocart_count,
            SUM(transaction_count) OVER item_prior AS item_prior_transaction_count,
            SUM(trigger_count) OVER item_prior AS item_prior_trigger_count
        FROM item_time_counts
        WINDOW item_prior AS (
            PARTITION BY itemid ORDER BY timestamp_ms
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        )
        """
    )


def _build_features(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE behavior_features_work AS
        SELECT
            snapshot.snapshot_id,
            snapshot.source_event_id,
            snapshot.timestamp_ms,
            snapshot.event_time_utc,
            snapshot.visitorid,
            snapshot.itemid,
            snapshot.session_number,
            snapshot.session_id,
            (snapshot.event = 'addtocart') AS current_event_is_addtocart,
            EXTRACT(HOUR FROM snapshot.event_time_utc)::UTINYINT AS event_hour_utc,
            EXTRACT(ISODOW FROM snapshot.event_time_utc)::UTINYINT
                AS event_day_of_week_utc,
            snapshot.same_timestamp_event_count::BIGINT AS same_timestamp_event_count,
            snapshot.milliseconds_since_session_start / 1000.0
                AS session_elapsed_seconds,
            (snapshot.timestamp_ms - user_history.previous_user_timestamp_ms) / 1000.0
                AS seconds_since_previous_user_event,
            (snapshot.timestamp_ms - user_history.previous_session_timestamp_ms) / 1000.0
                AS seconds_since_previous_session_event,
            (snapshot.timestamp_ms - item_history.previous_user_item_timestamp_ms) / 1000.0
                AS seconds_since_previous_user_item_event,
            (snapshot.timestamp_ms - item_history.previous_session_item_timestamp_ms) / 1000.0
                AS seconds_since_previous_session_item_event,
            COALESCE(user_history.session_prior_event_count, 0)::BIGINT
                AS session_prior_event_count,
            COALESCE(user_history.session_prior_view_count, 0)::BIGINT
                AS session_prior_view_count,
            COALESCE(user_history.session_prior_addtocart_count, 0)::BIGINT
                AS session_prior_addtocart_count,
            COALESCE(user_history.session_prior_transaction_count, 0)::BIGINT
                AS session_prior_transaction_count,
            COALESCE(user_history.session_prior_trigger_count, 0)::BIGINT
                AS session_prior_trigger_count,
            (COALESCE(user_history.session_prior_trigger_count, 0) + 1)::BIGINT
                AS session_trigger_index,
            COALESCE(item_history.session_item_prior_event_count, 0)::BIGINT
                AS session_item_prior_event_count,
            COALESCE(item_history.session_item_prior_view_count, 0)::BIGINT
                AS session_item_prior_view_count,
            COALESCE(item_history.session_item_prior_addtocart_count, 0)::BIGINT
                AS session_item_prior_addtocart_count,
            COALESCE(item_history.session_item_prior_trigger_count, 0)::BIGINT
                AS session_item_prior_trigger_count,
            (COALESCE(item_history.session_item_prior_trigger_count, 0) + 1)::BIGINT
                AS session_item_trigger_index,
            COALESCE(user_history.user_prior_event_count, 0)::BIGINT
                AS user_prior_event_count,
            COALESCE(user_history.user_prior_view_count, 0)::BIGINT
                AS user_prior_view_count,
            COALESCE(user_history.user_prior_addtocart_count, 0)::BIGINT
                AS user_prior_addtocart_count,
            COALESCE(user_history.user_prior_transaction_count, 0)::BIGINT
                AS user_prior_transaction_count,
            COALESCE(user_history.user_prior_trigger_count, 0)::BIGINT
                AS user_prior_trigger_count,
            (COALESCE(user_history.user_prior_trigger_count, 0) + 1)::BIGINT
                AS user_trigger_index,
            COALESCE(item_history.user_item_prior_event_count, 0)::BIGINT
                AS user_item_prior_event_count,
            COALESCE(item_history.user_item_prior_view_count, 0)::BIGINT
                AS user_item_prior_view_count,
            COALESCE(item_history.user_item_prior_addtocart_count, 0)::BIGINT
                AS user_item_prior_addtocart_count,
            COALESCE(item_history.user_item_prior_transaction_count, 0)::BIGINT
                AS user_item_prior_transaction_count,
            COALESCE(item_history.user_item_prior_trigger_count, 0)::BIGINT
                AS user_item_prior_trigger_count,
            (COALESCE(item_history.user_item_prior_trigger_count, 0) + 1)::BIGINT
                AS user_item_trigger_index,
            COALESCE(global_item_history.item_prior_event_count, 0)::BIGINT
                AS item_prior_event_count,
            COALESCE(global_item_history.item_prior_view_count, 0)::BIGINT
                AS item_prior_view_count,
            COALESCE(global_item_history.item_prior_addtocart_count, 0)::BIGINT
                AS item_prior_addtocart_count,
            COALESCE(global_item_history.item_prior_transaction_count, 0)::BIGINT
                AS item_prior_transaction_count,
            COALESCE(global_item_history.item_prior_trigger_count, 0)::BIGINT
                AS item_prior_trigger_count,
            COALESCE(user_history.user_prior_event_count, 0) = 0 AS is_user_first_seen,
            COALESCE(item_history.user_item_prior_event_count, 0) = 0
                AS is_user_item_first_seen,
            COALESCE(global_item_history.item_prior_event_count, 0) = 0
                AS is_item_first_seen,
            COALESCE(user_history.session_prior_addtocart_count, 0) > 0
                AS session_has_prior_addtocart,
            COALESCE(item_history.session_item_prior_addtocart_count, 0) > 0
                AS session_item_has_prior_addtocart,
            COALESCE(item_history.user_item_prior_transaction_count, 0) > 0
                AS user_item_was_purchased_before,
            CASE
                WHEN COALESCE(user_history.user_prior_trigger_count, 0) = 0 THEN 0.0
                ELSE COALESCE(user_history.user_prior_transaction_count, 0)::DOUBLE
                    / user_history.user_prior_trigger_count
            END AS user_prior_purchase_rate,
            CASE
                WHEN COALESCE(item_history.user_item_prior_trigger_count, 0) = 0 THEN 0.0
                ELSE COALESCE(item_history.user_item_prior_transaction_count, 0)::DOUBLE
                    / item_history.user_item_prior_trigger_count
            END AS user_item_prior_purchase_rate,
            CASE
                WHEN COALESCE(global_item_history.item_prior_trigger_count, 0) = 0 THEN 0.0
                ELSE COALESCE(global_item_history.item_prior_transaction_count, 0)::DOUBLE
                    / global_item_history.item_prior_trigger_count
            END AS item_prior_purchase_rate
        FROM snapshots_labeled AS snapshot
        JOIN user_time_history AS user_history
          USING (visitorid, session_number, timestamp_ms)
        JOIN user_item_time_history AS item_history
          USING (visitorid, itemid, session_number, timestamp_ms)
        JOIN item_time_history AS global_item_history
          USING (itemid, timestamp_ms)
        ORDER BY snapshot.snapshot_id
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
            COUNT(*)::BIGINT AS feature_row_count,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
            COUNT(*) FILTER (WHERE current_event_is_addtocart)::BIGINT
                AS addtocart_feature_rows,
            COUNT(*) FILTER (WHERE is_user_first_seen)::BIGINT AS first_seen_users,
            COUNT(*) FILTER (WHERE is_user_item_first_seen)::BIGINT
                AS first_seen_user_items,
            COUNT(*) FILTER (WHERE is_item_first_seen)::BIGINT AS first_seen_items,
            COUNT(*) FILTER (
                WHERE seconds_since_previous_user_event IS NULL
            )::BIGINT AS no_previous_user_event,
            COUNT(*) FILTER (
                WHERE seconds_since_previous_user_item_event IS NULL
            )::BIGINT AS no_previous_user_item_event
        FROM behavior_features_work
        """,
    )
    invalid = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*) FILTER (
                WHERE session_prior_event_count < 0
                   OR user_prior_event_count < 0
                   OR user_item_prior_event_count < 0
                   OR item_prior_event_count < 0
            )::BIGINT AS negative_counts,
            COUNT(*) FILTER (
                WHERE session_prior_event_count > user_prior_event_count
                   OR session_item_prior_event_count > user_item_prior_event_count
                   OR user_item_prior_event_count > user_prior_event_count
            )::BIGINT AS invalid_count_hierarchy,
            COUNT(*) FILTER (
                WHERE session_trigger_index < 1
                   OR session_item_trigger_index < 1
                   OR user_trigger_index < 1
                   OR user_item_trigger_index < 1
            )::BIGINT AS invalid_trigger_indices,
            COUNT(*) FILTER (
                WHERE seconds_since_previous_user_event < 0
                   OR seconds_since_previous_session_event < 0
                   OR seconds_since_previous_user_item_event < 0
                   OR seconds_since_previous_session_item_event < 0
            )::BIGINT AS negative_time_differences,
            (SELECT COUNT(*)
             FROM snapshots_labeled AS snapshot
             JOIN user_item_time_history AS history
               USING (visitorid, itemid, session_number, timestamp_ms)
             WHERE COALESCE(history.session_item_prior_transaction_count, 0) > 0)::BIGINT
                AS eligible_rows_with_prior_session_item_purchase
        FROM behavior_features_work
        """,
    )
    same_timestamp = _fetch_one_dict(
        connection,
        """
        SELECT COUNT(*)::BIGINT AS inconsistent_same_timestamp_history_groups
        FROM (
            SELECT visitorid, timestamp_ms
            FROM behavior_features_work
            GROUP BY visitorid, timestamp_ms
            HAVING COUNT(*) > 1
               AND (
                   COUNT(DISTINCT user_prior_event_count) > 1
                   OR COUNT(DISTINCT session_prior_event_count) > 1
               )
        ) inconsistent
        """,
    )
    distributions = _fetch_one_dict(
        connection,
        """
        SELECT
            QUANTILE_CONT(session_trigger_index, 0.50) AS session_trigger_index_p50,
            QUANTILE_CONT(session_trigger_index, 0.90) AS session_trigger_index_p90,
            QUANTILE_CONT(session_trigger_index, 0.99) AS session_trigger_index_p99,
            QUANTILE_CONT(user_item_trigger_index, 0.50) AS user_item_trigger_index_p50,
            QUANTILE_CONT(user_item_trigger_index, 0.90) AS user_item_trigger_index_p90,
            QUANTILE_CONT(item_prior_event_count, 0.50) AS item_prior_event_count_p50,
            QUANTILE_CONT(item_prior_event_count, 0.90) AS item_prior_event_count_p90,
            QUANTILE_CONT(session_elapsed_seconds, 0.50) AS session_elapsed_seconds_p50,
            QUANTILE_CONT(session_elapsed_seconds, 0.90) AS session_elapsed_seconds_p90
        FROM behavior_features_work
        """,
    )

    output_columns = _columns(connection, "behavior_features_work")
    forbidden_columns = [
        column
        for column in output_columns
        if any(fragment in column for fragment in FORBIDDEN_OUTPUT_FRAGMENTS)
    ]
    expected_columns = IDENTIFIER_COLUMNS + FEATURE_COLUMNS
    invariants = {
        "one_feature_row_per_snapshot": (
            summary["feature_row_count"] == source_checks["snapshot_count"]
            and summary["unique_snapshot_ids"] == source_checks["snapshot_count"]
        ),
        "feature_schema_matches_whitelist": output_columns == expected_columns,
        "no_future_or_label_columns": not forbidden_columns,
        "counts_and_indices_are_valid": (
            invalid["negative_counts"] == 0
            and invalid["invalid_count_hierarchy"] == 0
            and invalid["invalid_trigger_indices"] == 0
        ),
        "time_differences_are_nonnegative": invalid["negative_time_differences"] == 0,
        "eligible_rows_have_no_prior_same_session_item_purchase": (
            invalid["eligible_rows_with_prior_session_item_purchase"] == 0
        ),
        "same_timestamp_events_share_strict_prior_history": (
            same_timestamp["inconsistent_same_timestamp_history_groups"] == 0
        ),
    }
    return {
        "summary": summary,
        "invalid_checks": invalid,
        "same_timestamp_checks": same_timestamp,
        "feature_distributions": distributions,
        "identifier_columns": IDENTIFIER_COLUMNS,
        "feature_columns": FEATURE_COLUMNS,
        "output_columns": output_columns,
        "forbidden_columns_found": forbidden_columns,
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
                SELECT * FROM behavior_features_work ORDER BY snapshot_id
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
            raise FeatureBuildError(
                "Written behavior feature Parquet failed validation: "
                + json.dumps(checks, ensure_ascii=False)
            )
        os.replace(temporary_path, output_path)
        return checks
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def build_behavior_features(
    events_path: Path,
    snapshots_path: Path,
    output_path: Path,
    *,
    memory_limit: str = "4GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    events_path = events_path.resolve()
    snapshots_path = snapshots_path.resolve()
    output_path = output_path.resolve()
    for path in (events_path, snapshots_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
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
        temp_dir = events_path.parent / "duckdb_temp"
    temp_dir = temp_dir.resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"SET memory_limit = {_sql_string(memory_limit.upper())}")
        connection.execute(f"SET threads = {int(threads)}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET temp_directory = {_sql_string(temp_dir.as_posix())}")
        connection.execute(
            f"CREATE TEMP VIEW events_sessionized AS "
            f"SELECT * FROM read_parquet({_sql_string(events_path.as_posix())})"
        )
        connection.execute(
            f"CREATE TEMP VIEW snapshots_labeled AS "
            f"SELECT * FROM read_parquet({_sql_string(snapshots_path.as_posix())})"
        )

        print("[1/5] Validating module 2 and module 3 inputs ...", flush=True)
        schemas = _validate_schemas(connection)
        source_checks = _validate_sources(connection)
        print("[2/5] Building strict-prior user and session histories ...", flush=True)
        _build_history_tables(connection)
        print("[3/5] Joining behavioral features to prediction snapshots ...", flush=True)
        _build_features(connection)
        print("[4/5] Auditing feature boundaries and leakage whitelist ...", flush=True)
        audit = _audit(connection, source_checks)
        if not audit["all_invariants_passed"]:
            raise FeatureBuildError(
                "Module 4 invariants failed: "
                + json.dumps(audit["invariants"], ensure_ascii=False)
            )
        print("[5/5] Writing behavioral feature Parquet ...", flush=True)
        output_checks = _copy_output(
            connection,
            output_path,
            audit["summary"]["feature_row_count"],
        )
        audit["output_checks"] = output_checks
        audit["invariants"]["parquet_rows_match_features"] = (
            output_checks["parquet_row_count"] == audit["summary"]["feature_row_count"]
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
            "history_boundary": "strictly earlier timestamps only",
            "current_event_available": True,
            "memory_limit": memory_limit.upper(),
            "threads": threads,
        },
        "inputs": {
            "events": str(events_path),
            "snapshots": str(snapshots_path),
            **schemas,
        },
        "output": str(output_path),
        "output_size_mb": round(output_path.stat().st_size / 1024**2, 3),
        "source_checks": source_checks,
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
    distribution_rows = "\n".join(
        f"| `{name}` | {_fmt(value)} |"
        for name, value in report["audit"]["feature_distributions"].items()
    )
    invariant_rows = "\n".join(
        f"| `{name}` | {_fmt(passed)} |"
        for name, passed in report["audit"]["invariants"].items()
    )
    feature_rows = "\n".join(
        f"| {index} | `{name}` |"
        for index, name in enumerate(report["audit"]["feature_columns"], start=1)
    )
    return f"""# 模块 4：实时行为特征报告

状态：**{report['status']}**  
生成时间（UTC）：{report['generated_at_utc']}  
运行时间：{_fmt(report['elapsed_seconds'])} 秒

## 1. 结果

- 特征行数：{_fmt(summary['feature_row_count'])}
- 特征数量：{_fmt(len(report['audit']['feature_columns']))}
- 当前事件为加购：{_fmt(summary['addtocart_feature_rows'])}
- 用户首次出现：{_fmt(summary['first_seen_users'])}
- 用户—商品首次出现：{_fmt(summary['first_seen_user_items'])}
- 商品首次出现：{_fmt(summary['first_seen_items'])}
- 输出：`{report['output']}`
- 输出大小：{_fmt(report['output_size_mb'])} MB

## 2. 时间边界

所有历史计数和时间间隔只使用严格早于当前时间戳的事件。同一时间戳的其他事件不会进入历史。当前事件通过事件类型和“第几次触发”等字段进入特征。

输出没有复制模块 3 的标签、观察期或下一次购买字段。

## 3. 特征分布摘要

| 统计量 | 数值 |
| --- | ---: |
{distribution_rows}

## 4. 特征白名单

| 序号 | 特征 |
| ---: | --- |
{feature_rows}

## 5. 不变量

| 检查 | 结果 |
| --- | --- |
{invariant_rows}

本模块只构造行为特征。商品 `categoryid` 和 `available` 将在下一模块按预测时点进行历史有效连接。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module4_behavior_feature_report.json"
    markdown_path = report_dir / "module4_behavior_feature_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("data/interim/events_sessionized.parquet"),
    )
    parser.add_argument(
        "--snapshots",
        type=Path,
        default=Path("data/processed/snapshots_labeled.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/snapshot_behavior_features.parquet"),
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
        report = build_behavior_features(
            args.events,
            args.snapshots,
            args.output,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (FeatureBuildError, FileNotFoundError, FileExistsError, ValueError, duckdb.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Status: {report['status']}")
    print(f"Behavior features: {report['output']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
