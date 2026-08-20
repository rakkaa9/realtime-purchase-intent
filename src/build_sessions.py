"""Clean Retailrocket events and construct deterministic 15-minute sessions.

Run from the project root:

    python src/build_sessions.py

Only events.csv is read. The raw file is never modified. The output contains
typed, deduplicated, sessionized events but no labels or model features.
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
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_COLUMNS = ["timestamp", "visitorid", "event", "itemid", "transactionid"]
EXPECTED_EVENTS = {"view", "addtocart", "transaction"}


class SessionBuildError(RuntimeError):
    """Raised when cleaned sessions cannot be built safely."""


def _sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _validate_header(path: Path) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            actual = next(reader)
        except StopIteration as exc:
            raise SessionBuildError(f"{path.name} is empty.") from exc
    if actual != EXPECTED_COLUMNS:
        raise SessionBuildError(
            f"{path.name} header mismatch. Expected {EXPECTED_COLUMNS}, got {actual}."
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


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def _check_source(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS raw_row_count,
            COUNT(*) FILTER (WHERE timestamp IS NULL)::BIGINT AS null_timestamp,
            COUNT(*) FILTER (WHERE visitorid IS NULL)::BIGINT AS null_visitorid,
            COUNT(*) FILTER (WHERE event IS NULL)::BIGINT AS null_event,
            COUNT(*) FILTER (WHERE itemid IS NULL)::BIGINT AS null_itemid,
            COUNT(*) FILTER (
                WHERE timestamp IS NOT NULL AND TRY_CAST(timestamp AS BIGINT) IS NULL
            )::BIGINT AS invalid_timestamp,
            COUNT(*) FILTER (
                WHERE visitorid IS NOT NULL AND TRY_CAST(visitorid AS BIGINT) IS NULL
            )::BIGINT AS invalid_visitorid,
            COUNT(*) FILTER (
                WHERE itemid IS NOT NULL AND TRY_CAST(itemid AS BIGINT) IS NULL
            )::BIGINT AS invalid_itemid,
            COUNT(*) FILTER (
                WHERE transactionid IS NOT NULL
                  AND TRY_CAST(transactionid AS BIGINT) IS NULL
            )::BIGINT AS invalid_transactionid,
            COUNT(*) FILTER (
                WHERE event = 'transaction' AND transactionid IS NULL
            )::BIGINT AS transaction_missing_id,
            COUNT(*) FILTER (
                WHERE event <> 'transaction' AND transactionid IS NOT NULL
            )::BIGINT AS non_transaction_with_id
        FROM events_raw
        """,
    )
    unexpected = _fetch_all_dicts(
        connection,
        """
        SELECT event, COUNT(*)::BIGINT AS row_count
        FROM events_raw
        WHERE event IS NOT NULL
          AND event NOT IN ('view', 'addtocart', 'transaction')
        GROUP BY event
        ORDER BY row_count DESC, event
        """,
    )
    checks["unexpected_events"] = unexpected

    invalid_fields = [
        key
        for key in (
            "null_timestamp",
            "null_visitorid",
            "null_event",
            "null_itemid",
            "invalid_timestamp",
            "invalid_visitorid",
            "invalid_itemid",
            "invalid_transactionid",
            "transaction_missing_id",
            "non_transaction_with_id",
        )
        if checks.get(key, 0)
    ]
    if invalid_fields or unexpected:
        details = {key: checks[key] for key in invalid_fields}
        if unexpected:
            details["unexpected_events"] = unexpected
        raise SessionBuildError(
            "events.csv failed module 2 source validation: "
            + json.dumps(details, ensure_ascii=False)
        )
    return checks


def _build_tables(connection: duckdb.DuckDBPyConnection, gap_ms: int) -> None:
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE events_clean_base AS
        SELECT DISTINCT
            CAST(timestamp AS BIGINT) AS timestamp_ms,
            CAST(visitorid AS BIGINT) AS visitorid,
            event,
            CAST(itemid AS BIGINT) AS itemid,
            CAST(transactionid AS BIGINT) AS transactionid,
            CASE event
                WHEN 'view' THEN 1
                WHEN 'addtocart' THEN 2
                WHEN 'transaction' THEN 3
            END::UTINYINT AS event_priority
        FROM events_raw
        """
    )

    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE event_time_sessions AS
        WITH unique_times AS (
            SELECT DISTINCT visitorid, timestamp_ms
            FROM events_clean_base
        ), with_previous AS (
            SELECT
                visitorid,
                timestamp_ms,
                LAG(timestamp_ms) OVER (
                    PARTITION BY visitorid ORDER BY timestamp_ms
                ) AS previous_timestamp_ms
            FROM unique_times
        ), with_boundary AS (
            SELECT
                *,
                CASE
                    WHEN previous_timestamp_ms IS NULL THEN 1
                    WHEN timestamp_ms - previous_timestamp_ms > {int(gap_ms)} THEN 1
                    ELSE 0
                END::UTINYINT AS is_session_start
            FROM with_previous
        )
        SELECT
            *,
            SUM(is_session_start) OVER (
                PARTITION BY visitorid
                ORDER BY timestamp_ms
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            )::BIGINT AS session_number
        FROM with_boundary
        """
    )

    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE events_sessionized_work AS
        WITH joined AS (
            SELECT
                event.*,
                sessions.previous_timestamp_ms,
                sessions.is_session_start,
                sessions.session_number,
                COUNT(*) OVER (
                    PARTITION BY event.visitorid, event.timestamp_ms
                )::BIGINT AS same_timestamp_event_count
            FROM events_clean_base AS event
            JOIN event_time_sessions AS sessions
              USING (visitorid, timestamp_ms)
        ), with_session_start AS (
            SELECT
                *,
                MIN(timestamp_ms) OVER (
                    PARTITION BY visitorid, session_number
                )::BIGINT AS session_start_timestamp_ms,
                MIN(timestamp_ms) FILTER (WHERE event = 'transaction') OVER (
                    PARTITION BY visitorid, session_number, itemid
                )::BIGINT AS first_item_purchase_timestamp_ms
            FROM joined
        )
        SELECT
            *,
            event IN ('view', 'addtocart') AS is_prediction_trigger,
            event IN ('view', 'addtocart')
                AND (
                    first_item_purchase_timestamp_ms IS NULL
                    OR first_item_purchase_timestamp_ms >= timestamp_ms
                ) AS is_prediction_eligible
        FROM with_session_start
        """
    )


def _audit(
    connection: duckdb.DuckDBPyConnection,
    source_checks: dict[str, Any],
    gap_ms: int,
) -> dict[str, Any]:
    summary = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS cleaned_row_count,
            COUNT(DISTINCT visitorid)::BIGINT AS unique_visitors,
            COUNT(DISTINCT itemid)::BIGINT AS unique_items,
            COUNT(DISTINCT (visitorid, session_number))::BIGINT AS session_count,
            COUNT(*) FILTER (WHERE is_session_start = 1)::BIGINT AS session_start_rows,
            COUNT(DISTINCT (visitorid, timestamp_ms)) FILTER (
                WHERE is_session_start = 1
            )::BIGINT AS session_start_timestamps,
            COUNT(*) FILTER (WHERE is_prediction_trigger)::BIGINT AS trigger_event_count,
            COUNT(*) FILTER (WHERE is_prediction_eligible)::BIGINT
                AS eligible_prediction_event_count,
            COUNT(*) FILTER (
                WHERE is_prediction_trigger AND NOT is_prediction_eligible
            )::BIGINT AS excluded_after_purchase_count,
            MIN(timestamp_ms)::BIGINT AS min_timestamp_ms,
            MAX(timestamp_ms)::BIGINT AS max_timestamp_ms
        FROM events_sessionized_work
        """,
    )
    summary["raw_row_count"] = source_checks["raw_row_count"]
    summary["removed_exact_duplicates"] = (
        source_checks["raw_row_count"] - summary["cleaned_row_count"]
    )

    event_counts = _fetch_all_dicts(
        connection,
        """
        SELECT event, COUNT(*)::BIGINT AS row_count
        FROM events_sessionized_work
        GROUP BY event
        ORDER BY CASE event
            WHEN 'view' THEN 1
            WHEN 'addtocart' THEN 2
            WHEN 'transaction' THEN 3
        END
        """,
    )
    simultaneous = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS multi_event_timestamp_groups,
            COALESCE(SUM(event_count), 0)::BIGINT AS rows_in_groups,
            COUNT(*) FILTER (WHERE distinct_event_types > 1)::BIGINT
                AS mixed_event_timestamp_groups
        FROM (
            SELECT
                visitorid,
                timestamp_ms,
                COUNT(*)::BIGINT AS event_count,
                COUNT(DISTINCT event)::BIGINT AS distinct_event_types
            FROM events_sessionized_work
            GROUP BY visitorid, timestamp_ms
            HAVING COUNT(*) > 1
        ) grouped
        """,
    )
    boundary = _fetch_one_dict(
        connection,
        f"""
        SELECT
            COUNT(*) FILTER (
                WHERE previous_timestamp_ms IS NOT NULL
                  AND timestamp_ms - previous_timestamp_ms = {int(gap_ms)}
            )::BIGINT AS gaps_exactly_at_boundary,
            COUNT(*) FILTER (
                WHERE previous_timestamp_ms IS NOT NULL
                  AND timestamp_ms - previous_timestamp_ms > {int(gap_ms)}
            )::BIGINT AS gaps_above_boundary,
            COUNT(*) FILTER (
                WHERE previous_timestamp_ms IS NOT NULL
                  AND timestamp_ms - previous_timestamp_ms <= {int(gap_ms)}
                  AND is_session_start = 1
            )::BIGINT AS invalid_starts_at_or_below_boundary,
            COUNT(*) FILTER (
                WHERE previous_timestamp_ms IS NOT NULL
                  AND timestamp_ms - previous_timestamp_ms > {int(gap_ms)}
                  AND is_session_start = 0
            )::BIGINT AS missing_starts_above_boundary
        FROM event_time_sessions
        """,
    )
    eligibility = _fetch_one_dict(
        connection,
        """
        SELECT COUNT(*)::BIGINT AS invalid_eligible_after_earlier_purchase
        FROM events_sessionized_work
        WHERE is_prediction_eligible
          AND first_item_purchase_timestamp_ms < timestamp_ms
        """,
    )

    invariants = {
        "row_accounting": (
            summary["raw_row_count"]
            == summary["cleaned_row_count"] + summary["removed_exact_duplicates"]
        ),
        "one_start_per_session": (
            summary["session_count"] == summary["session_start_timestamps"]
        ),
        "boundary_at_or_below_stays_in_session": (
            boundary["invalid_starts_at_or_below_boundary"] == 0
        ),
        "boundary_above_starts_new_session": (
            boundary["missing_starts_above_boundary"] == 0
        ),
        "purchase_eligibility_uses_strictly_earlier_time": (
            eligibility["invalid_eligible_after_earlier_purchase"] == 0
        ),
    }
    return {
        "summary": summary,
        "event_counts": event_counts,
        "same_timestamp_checks": simultaneous,
        "session_boundary_checks": boundary,
        "eligibility_checks": eligibility,
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
    }


def _copy_output(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
    *,
    expected_rows: int,
    overwrite: bool,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace derived output."
        )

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
                SELECT
                    ROW_NUMBER() OVER (
                        ORDER BY
                            visitorid,
                            timestamp_ms,
                            event_priority,
                            itemid,
                            transactionid NULLS FIRST
                    )::BIGINT AS event_id,
                    timestamp_ms,
                    TO_TIMESTAMP(timestamp_ms / 1000.0) AS event_time_utc,
                    visitorid,
                    event,
                    event_priority,
                    itemid,
                    transactionid,
                    session_number,
                    CAST(visitorid AS VARCHAR) || '_' || CAST(session_number AS VARCHAR)
                        AS session_id,
                    session_start_timestamp_ms,
                    TO_TIMESTAMP(session_start_timestamp_ms / 1000.0)
                        AS session_start_time_utc,
                    timestamp_ms - session_start_timestamp_ms
                        AS milliseconds_since_session_start,
                    same_timestamp_event_count,
                    is_prediction_trigger,
                    is_prediction_eligible
                FROM events_sessionized_work
                ORDER BY
                    visitorid,
                    timestamp_ms,
                    event_priority,
                    itemid,
                    transactionid NULLS FIRST
            ) TO {_sql_string(temporary_path.resolve().as_posix())}
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        output_checks = _fetch_one_dict(
            connection,
            f"""
            SELECT
                COUNT(*)::BIGINT AS parquet_row_count,
                COUNT(DISTINCT event_id)::BIGINT AS unique_event_ids,
                MIN(event_id)::BIGINT AS min_event_id,
                MAX(event_id)::BIGINT AS max_event_id
            FROM read_parquet({_sql_string(temporary_path.resolve().as_posix())})
            """,
        )
        if (
            output_checks["parquet_row_count"] != expected_rows
            or output_checks["unique_event_ids"] != expected_rows
            or output_checks["min_event_id"] != 1
            or output_checks["max_event_id"] != expected_rows
        ):
            raise SessionBuildError(
                "Written Parquet failed row or event_id validation: "
                + json.dumps(output_checks, ensure_ascii=False)
            )
        os.replace(temporary_path, output_path)
        return output_checks
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def build_sessions(
    events_path: Path,
    output_path: Path,
    *,
    session_gap_minutes: int = 15,
    memory_limit: str = "4GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build the sessionized Parquet file and return its audit dictionary."""
    started_at = time.perf_counter()
    events_path = events_path.resolve()
    output_path = output_path.resolve()
    if not events_path.is_file():
        raise FileNotFoundError(f"Missing input file: {events_path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace derived output."
        )
    _validate_header(events_path)
    if session_gap_minutes < 1:
        raise ValueError("session_gap_minutes must be at least 1.")
    if not re.fullmatch(r"[1-9][0-9]*(?:MB|GB)", memory_limit.upper()):
        raise ValueError("memory_limit must look like '512MB' or '4GB'.")
    if threads is None:
        threads = max(1, min(8, os.cpu_count() or 1))
    if threads < 1:
        raise ValueError("threads must be at least 1.")
    if temp_dir is None:
        temp_dir = output_path.parent / "duckdb_temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    gap_ms = session_gap_minutes * 60 * 1000

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"SET memory_limit = {_sql_string(memory_limit.upper())}")
        connection.execute(f"SET threads = {int(threads)}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET temp_directory = {_sql_string(temp_dir.as_posix())}")
        connection.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE events_raw AS
            SELECT * FROM read_csv(
                {_sql_string(events_path.as_posix())},
                header = true,
                all_varchar = true,
                auto_detect = true,
                sample_size = 20480,
                ignore_errors = false
            )
            """
        )

        print("[1/4] Validating events.csv ...", flush=True)
        source_checks = _check_source(connection)
        print("[2/4] Removing exact duplicates and constructing sessions ...", flush=True)
        _build_tables(connection, gap_ms)
        print("[3/4] Auditing session and purchase-eligibility rules ...", flush=True)
        audit = _audit(connection, source_checks, gap_ms)
        if not audit["all_invariants_passed"]:
            raise SessionBuildError(
                "Module 2 invariants failed: "
                + json.dumps(audit["invariants"], ensure_ascii=False)
            )
        print("[4/4] Writing sessionized Parquet ...", flush=True)
        output_checks = _copy_output(
            connection,
            output_path,
            expected_rows=audit["summary"]["cleaned_row_count"],
            overwrite=overwrite,
        )
        audit["output_checks"] = output_checks
        audit["invariants"]["parquet_rows_match_cleaned_rows"] = (
            output_checks["parquet_row_count"] == audit["summary"]["cleaned_row_count"]
        )
        audit["invariants"]["event_id_is_unique_and_contiguous"] = (
            output_checks["unique_event_ids"] == audit["summary"]["cleaned_row_count"]
            and output_checks["min_event_id"] == 1
            and output_checks["max_event_id"] == audit["summary"]["cleaned_row_count"]
        )
        audit["all_invariants_passed"] = all(audit["invariants"].values())
    finally:
        connection.close()

    result = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "status": "PASS",
        "runtime": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "platform": platform.platform(),
        },
        "settings": {
            "session_gap_minutes": session_gap_minutes,
            "session_gap_rule": "same session when gap <= threshold; new session when gap > threshold",
            "same_timestamp_history_rule": (
                "other events at the same timestamp are not treated as earlier history"
            ),
            "memory_limit": memory_limit.upper(),
            "threads": threads,
        },
        "input": str(events_path),
        "output": str(output_path),
        "output_size_mb": round(output_path.stat().st_size / 1024**2, 3),
        "audit": audit,
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
    }
    return _json_safe(result)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "通过" if value else "失败"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.3f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["audit"]["summary"]
    boundary = report["audit"]["session_boundary_checks"]
    simultaneous = report["audit"]["same_timestamp_checks"]
    event_rows = "\n".join(
        f"| {row['event']} | {_fmt(row['row_count'])} |"
        for row in report["audit"]["event_counts"]
    )
    invariant_rows = "\n".join(
        f"| `{name}` | {_fmt(passed)} |"
        for name, passed in report["audit"]["invariants"].items()
    )
    return f"""# 模块 2：事件清洗与会话构造报告

状态：**{report['status']}**  
生成时间（UTC）：{report['generated_at_utc']}  
运行时间：{_fmt(report['elapsed_seconds'])} 秒

## 1. 处理结果

- 原始事件：{_fmt(summary['raw_row_count'])}
- 清洗后事件：{_fmt(summary['cleaned_row_count'])}
- 删除的完全重复事件：{_fmt(summary['removed_exact_duplicates'])}
- 用户：{_fmt(summary['unique_visitors'])}
- 商品：{_fmt(summary['unique_items'])}
- 15 分钟会话：{_fmt(summary['session_count'])}
- 预测触发事件：{_fmt(summary['trigger_event_count'])}
- 符合预测资格的事件：{_fmt(summary['eligible_prediction_event_count'])}
- 因本会话已购买当前商品而排除：{_fmt(summary['excluded_after_purchase_count'])}

| 事件类型 | 行数 |
| --- | ---: |
{event_rows}

## 2. 已执行规则

- 只删除五个原始字段完全一致的重复行。
- 相邻时间戳间隔小于或等于 {report['settings']['session_gap_minutes']} 分钟时属于同一会话，超过时开启新会话。
- 会话在用户层级构造，浏览、加购和交易事件均参与时间间隔计算。
- 同一时间戳的其他事件不被视作当前事件的历史。
- `view` 和 `addtocart` 是预测触发事件，`transaction` 只用于记录购买状态。
- 当前会话中严格早于当前时点已经购买当前商品时，该触发事件不再具有预测资格。

## 3. 边界与同时间戳审计

- 恰好等于会话阈值的相邻时间点：{_fmt(boundary['gaps_exactly_at_boundary'])}
- 大于会话阈值的相邻时间点：{_fmt(boundary['gaps_above_boundary'])}
- 用户同时间戳多事件组：{_fmt(simultaneous['multi_event_timestamp_groups'])}
- 同时间戳包含不同事件类型的组：{_fmt(simultaneous['mixed_event_timestamp_groups'])}

| 不变量 | 结果 |
| --- | --- |
{invariant_rows}

## 4. 输出

- 文件：`{report['output']}`
- 大小：{_fmt(report['output_size_mb'])} MB
- 内容：类型转换、去重、会话编号和预测资格标记后的完整事件。

本模块没有创建购买标签、模型特征或训练样本。`same_timestamp_event_count` 只用于审计，不能把同时间戳的其他事件当作已知历史。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module2_session_report.json"
    markdown_path = report_dir / "module2_session_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path("data/raw/events.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/interim/events_sessionized.parquet")
    )
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--session-gap-minutes", type=int, default=15)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing derived Parquet output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_sessions(
            args.events,
            args.output,
            session_gap_minutes=args.session_gap_minutes,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (SessionBuildError, FileNotFoundError, FileExistsError, ValueError, duckdb.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Status: {report['status']}")
    print(f"Sessionized events: {report['output']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
