"""Create eligible prediction snapshots and future-purchase labels.

Run from the project root after module 2:

    python src/build_labels.py

The output contains label and audit columns. It does not contain engineered
model features, and future-looking columns must never be used as X variables.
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
from pathlib import Path
from typing import Any

import duckdb


LABEL_WINDOWS: tuple[tuple[str, int], ...] = (
    ("5m", 5 * 60 * 1000),
    ("15m", 15 * 60 * 1000),
    ("30m", 30 * 60 * 1000),
    ("1h", 60 * 60 * 1000),
    ("2h", 2 * 60 * 60 * 1000),
)
MAIN_WINDOW = "15m"
REQUIRED_COLUMNS = {
    "event_id",
    "timestamp_ms",
    "event_time_utc",
    "visitorid",
    "event",
    "event_priority",
    "itemid",
    "transactionid",
    "session_number",
    "session_id",
    "session_start_timestamp_ms",
    "session_start_time_utc",
    "milliseconds_since_session_start",
    "same_timestamp_event_count",
    "is_prediction_trigger",
    "is_prediction_eligible",
}


class LabelBuildError(RuntimeError):
    """Raised when snapshots or labels cannot be built safely."""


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
    if hasattr(value, "item"):
        return value.item()
    return value


def _validate_input_schema(connection: duckdb.DuckDBPyConnection) -> list[str]:
    columns = [
        row[0]
        for row in connection.execute("DESCRIBE events_sessionized").fetchall()
    ]
    missing = sorted(REQUIRED_COLUMNS - set(columns))
    if missing:
        raise LabelBuildError(f"Module 2 Parquet is missing columns: {missing}")
    return columns


def _validate_source(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS event_row_count,
            COUNT(DISTINCT event_id)::BIGINT AS unique_event_ids,
            COUNT(*) FILTER (WHERE event_id IS NULL)::BIGINT AS null_event_id,
            COUNT(*) FILTER (WHERE timestamp_ms IS NULL)::BIGINT AS null_timestamp,
            COUNT(*) FILTER (WHERE visitorid IS NULL)::BIGINT AS null_visitorid,
            COUNT(*) FILTER (WHERE itemid IS NULL)::BIGINT AS null_itemid,
            COUNT(*) FILTER (WHERE session_id IS NULL)::BIGINT AS null_session_id,
            COUNT(*) FILTER (WHERE is_prediction_trigger)::BIGINT AS trigger_count,
            COUNT(*) FILTER (WHERE is_prediction_eligible)::BIGINT AS eligible_count,
            COUNT(*) FILTER (
                WHERE is_prediction_trigger <> (event IN ('view', 'addtocart'))
            )::BIGINT AS invalid_trigger_flags,
            COUNT(*) FILTER (
                WHERE is_prediction_eligible AND NOT is_prediction_trigger
            )::BIGINT AS eligible_non_triggers,
            MIN(timestamp_ms)::BIGINT AS dataset_start_timestamp_ms,
            MAX(timestamp_ms)::BIGINT AS dataset_end_timestamp_ms
        FROM events_sessionized
        """,
    )
    invalid = {
        key: checks[key]
        for key in (
            "null_event_id",
            "null_timestamp",
            "null_visitorid",
            "null_itemid",
            "null_session_id",
            "invalid_trigger_flags",
            "eligible_non_triggers",
        )
        if checks.get(key, 0)
    }
    if checks["event_row_count"] != checks["unique_event_ids"]:
        invalid["duplicate_event_ids"] = (
            checks["event_row_count"] - checks["unique_event_ids"]
        )
    if invalid:
        raise LabelBuildError(
            "Module 2 Parquet failed source validation: "
            + json.dumps(invalid, ensure_ascii=False)
        )
    return checks


def _label_select_expressions(dataset_end_ms: int) -> str:
    expressions: list[str] = []
    for name, horizon_ms in LABEL_WINDOWS:
        observed = f"timestamp_ms <= {int(dataset_end_ms - horizon_ms)}"
        expressions.extend(
            [
                f"({observed}) AS is_observed_{name}",
                (
                    "CASE "
                    f"WHEN NOT ({observed}) THEN NULL "
                    "WHEN next_purchase_timestamp_ms IS NOT NULL "
                    f" AND next_purchase_timestamp_ms <= timestamp_ms + {horizon_ms} "
                    "THEN TRUE ELSE FALSE END AS label_purchase_"
                    f"{name}"
                ),
            ]
        )
    return ",\n            ".join(expressions)


def _build_work_tables(
    connection: duckdb.DuckDBPyConnection,
    dataset_end_ms: int,
) -> None:
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE user_item_time_points AS
        SELECT
            visitorid,
            itemid,
            timestamp_ms,
            BOOL_OR(event = 'transaction') AS has_purchase
        FROM events_sessionized
        GROUP BY visitorid, itemid, timestamp_ms
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE next_purchase_by_time AS
        SELECT
            visitorid,
            itemid,
            timestamp_ms,
            MIN(CASE WHEN has_purchase THEN timestamp_ms END) OVER (
                PARTITION BY visitorid, itemid
                ORDER BY timestamp_ms
                ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING
            )::BIGINT AS next_purchase_timestamp_ms
        FROM user_item_time_points
        """
    )
    labels = _label_select_expressions(dataset_end_ms)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE snapshots_labeled_work AS
        WITH eligible AS (
            SELECT
                ROW_NUMBER() OVER (ORDER BY event.event_id)::BIGINT AS snapshot_id,
                event.event_id AS source_event_id,
                event.timestamp_ms,
                event.event_time_utc,
                event.visitorid,
                event.itemid,
                event.event,
                event.event_priority,
                event.session_number,
                event.session_id,
                event.session_start_timestamp_ms,
                event.session_start_time_utc,
                event.milliseconds_since_session_start,
                event.same_timestamp_event_count,
                next_purchase.next_purchase_timestamp_ms
            FROM events_sessionized AS event
            JOIN next_purchase_by_time AS next_purchase
              USING (visitorid, itemid, timestamp_ms)
            WHERE event.is_prediction_eligible
        )
        SELECT
            *,
            TO_TIMESTAMP(next_purchase_timestamp_ms / 1000.0)
                AS next_purchase_time_utc,
            next_purchase_timestamp_ms - timestamp_ms
                AS milliseconds_to_next_purchase,
            {labels}
        FROM eligible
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
            COUNT(*)::BIGINT AS snapshot_count,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
            COUNT(DISTINCT source_event_id)::BIGINT AS unique_source_event_ids,
            MIN(snapshot_id)::BIGINT AS min_snapshot_id,
            MAX(snapshot_id)::BIGINT AS max_snapshot_id,
            COUNT(*) FILTER (WHERE event = 'view')::BIGINT AS view_snapshots,
            COUNT(*) FILTER (WHERE event = 'addtocart')::BIGINT AS addtocart_snapshots,
            COUNT(*) FILTER (
                WHERE next_purchase_timestamp_ms IS NOT NULL
            )::BIGINT AS snapshots_with_later_purchase,
            COUNT(*) FILTER (
                WHERE next_purchase_timestamp_ms <= timestamp_ms
            )::BIGINT AS invalid_non_future_purchases
        FROM snapshots_labeled_work
        """,
    )

    window_selects: list[str] = []
    for name, horizon_ms in LABEL_WINDOWS:
        window_selects.append(
            f"""
            SELECT
                {_sql_string(name)} AS window,
                {horizon_ms}::BIGINT AS horizon_ms,
                COUNT(*) FILTER (WHERE is_observed_{name})::BIGINT AS observed_snapshots,
                COUNT(*) FILTER (WHERE NOT is_observed_{name})::BIGINT AS censored_snapshots,
                COUNT(*) FILTER (WHERE label_purchase_{name})::BIGINT AS positive_snapshots,
                COUNT(*) FILTER (
                    WHERE is_observed_{name} AND NOT label_purchase_{name}
                )::BIGINT AS negative_snapshots,
                AVG(CAST(label_purchase_{name} AS DOUBLE)) FILTER (
                    WHERE is_observed_{name}
                ) AS positive_rate,
                COUNT(*) FILTER (
                    WHERE is_observed_{name} AND label_purchase_{name} IS NULL
                )::BIGINT AS invalid_null_when_observed,
                COUNT(*) FILTER (
                    WHERE NOT is_observed_{name} AND label_purchase_{name} IS NOT NULL
                )::BIGINT AS invalid_label_when_censored,
                COUNT(*) FILTER (
                    WHERE label_purchase_{name}
                      AND (
                          milliseconds_to_next_purchase <= 0
                          OR milliseconds_to_next_purchase > {horizon_ms}
                      )
                )::BIGINT AS invalid_positive_boundary
            FROM snapshots_labeled_work
            """
        )
    window_stats = _fetch_all_dicts(connection, " UNION ALL ".join(window_selects))

    monotonicity = _fetch_one_dict(
        connection,
        """
        SELECT COUNT(*)::BIGINT AS non_monotonic_fully_observed_labels
        FROM snapshots_labeled_work
        WHERE is_observed_2h
          AND NOT (
              CAST(label_purchase_5m AS INTEGER)
              <= CAST(label_purchase_15m AS INTEGER)
              AND CAST(label_purchase_15m AS INTEGER)
              <= CAST(label_purchase_30m AS INTEGER)
              AND CAST(label_purchase_30m AS INTEGER)
              <= CAST(label_purchase_1h AS INTEGER)
              AND CAST(label_purchase_1h AS INTEGER)
              <= CAST(label_purchase_2h AS INTEGER)
          )
        """,
    )
    same_timestamp = _fetch_one_dict(
        connection,
        """
        SELECT COUNT(*)::BIGINT AS snapshots_with_same_timestamp_purchase
        FROM snapshots_labeled_work AS snapshot
        WHERE EXISTS (
            SELECT 1
            FROM events_sessionized AS event
            WHERE event.visitorid = snapshot.visitorid
              AND event.itemid = snapshot.itemid
              AND event.timestamp_ms = snapshot.timestamp_ms
              AND event.event = 'transaction'
        )
        """,
    )

    window_invariants = all(
        row["observed_snapshots"] + row["censored_snapshots"]
        == summary["snapshot_count"]
        and row["positive_snapshots"] + row["negative_snapshots"]
        == row["observed_snapshots"]
        and row["invalid_null_when_observed"] == 0
        and row["invalid_label_when_censored"] == 0
        and row["invalid_positive_boundary"] == 0
        for row in window_stats
    )
    invariants = {
        "one_snapshot_per_eligible_source_event": (
            summary["snapshot_count"] == source_checks["eligible_count"]
            and summary["unique_source_event_ids"] == source_checks["eligible_count"]
        ),
        "snapshot_id_is_unique_and_contiguous": (
            summary["unique_snapshot_ids"] == summary["snapshot_count"]
            and summary["min_snapshot_id"] == 1
            and summary["max_snapshot_id"] == summary["snapshot_count"]
        ),
        "next_purchase_is_strictly_future": summary["invalid_non_future_purchases"] == 0,
        "observed_and_censored_labels_are_consistent": window_invariants,
        "labels_are_monotonic_across_windows": (
            monotonicity["non_monotonic_fully_observed_labels"] == 0
        ),
    }
    return {
        "summary": summary,
        "window_stats": window_stats,
        "same_timestamp_checks": same_timestamp,
        "monotonicity_checks": monotonicity,
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
    }


def _copy_output(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
    *,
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
                SELECT *
                FROM snapshots_labeled_work
                ORDER BY snapshot_id
            ) TO {_sql_string(temporary_path.resolve().as_posix())}
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        checks = _fetch_one_dict(
            connection,
            f"""
            SELECT
                COUNT(*)::BIGINT AS parquet_row_count,
                COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
                MIN(snapshot_id)::BIGINT AS min_snapshot_id,
                MAX(snapshot_id)::BIGINT AS max_snapshot_id
            FROM read_parquet({_sql_string(temporary_path.resolve().as_posix())})
            """,
        )
        if (
            checks["parquet_row_count"] != expected_rows
            or checks["unique_snapshot_ids"] != expected_rows
            or checks["min_snapshot_id"] != 1
            or checks["max_snapshot_id"] != expected_rows
        ):
            raise LabelBuildError(
                "Written snapshot Parquet failed validation: "
                + json.dumps(checks, ensure_ascii=False)
            )
        os.replace(temporary_path, output_path)
        return checks
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def build_labels(
    input_path: Path,
    output_path: Path,
    *,
    memory_limit: str = "4GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build labeled snapshots and return the module 3 audit report."""
    started_at = time.perf_counter()
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing module 2 input: {input_path}")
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
        temp_dir = input_path.parent / "duckdb_temp"
    temp_dir = temp_dir.resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"SET memory_limit = {_sql_string(memory_limit.upper())}")
        connection.execute(f"SET threads = {int(threads)}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET temp_directory = {_sql_string(temp_dir.as_posix())}")
        connection.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW events_sessionized AS
            SELECT * FROM read_parquet({_sql_string(input_path.as_posix())})
            """
        )

        print("[1/4] Validating module 2 Parquet ...", flush=True)
        input_columns = _validate_input_schema(connection)
        source_checks = _validate_source(connection)
        dataset_end_ms = source_checks["dataset_end_timestamp_ms"]
        print("[2/4] Finding each user-item's next strictly future purchase ...", flush=True)
        _build_work_tables(connection, dataset_end_ms)
        print("[3/4] Auditing labels and observation windows ...", flush=True)
        audit = _audit(connection, source_checks)
        if not audit["all_invariants_passed"]:
            raise LabelBuildError(
                "Module 3 invariants failed: "
                + json.dumps(audit["invariants"], ensure_ascii=False)
            )
        print("[4/4] Writing labeled snapshots Parquet ...", flush=True)
        output_checks = _copy_output(
            connection,
            output_path,
            expected_rows=audit["summary"]["snapshot_count"],
        )
        audit["output_checks"] = output_checks
        audit["invariants"]["parquet_rows_match_snapshots"] = (
            output_checks["parquet_row_count"] == audit["summary"]["snapshot_count"]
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
            "main_label_window": MAIN_WINDOW,
            "label_windows": [name for name, _ in LABEL_WINDOWS],
            "label_interval": "(snapshot_time, snapshot_time + horizon]",
            "observation_end_timestamp_ms": dataset_end_ms,
            "memory_limit": memory_limit.upper(),
            "threads": threads,
        },
        "input": str(input_path),
        "input_columns": input_columns,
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
        return f"{value:,.6f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["audit"]["summary"]
    window_rows = "\n".join(
        "| {window} | {observed} | {censored} | {positive} | {negative} | {rate} |".format(
            window=row["window"],
            observed=_fmt(row["observed_snapshots"]),
            censored=_fmt(row["censored_snapshots"]),
            positive=_fmt(row["positive_snapshots"]),
            negative=_fmt(row["negative_snapshots"]),
            rate=(
                f"{row['positive_rate']:.4%}"
                if row["positive_rate"] is not None
                else "—"
            ),
        )
        for row in report["audit"]["window_stats"]
    )
    invariant_rows = "\n".join(
        f"| `{name}` | {_fmt(passed)} |"
        for name, passed in report["audit"]["invariants"].items()
    )
    return f"""# 模块 3：预测快照与购买标签报告

状态：**{report['status']}**  
生成时间（UTC）：{report['generated_at_utc']}  
运行时间：{_fmt(report['elapsed_seconds'])} 秒

## 1. 快照结果

- 符合资格的预测快照：{_fmt(summary['snapshot_count'])}
- 浏览快照：{_fmt(summary['view_snapshots'])}
- 加购快照：{_fmt(summary['addtocart_snapshots'])}
- 后续曾购买当前商品的快照：{_fmt(summary['snapshots_with_later_purchase'])}
- 数据观察终点（毫秒）：{_fmt(report['settings']['observation_end_timestamp_ms'])}

## 2. 多窗口标签

标签区间统一为 `(t, t+horizon]`。观察期不足时标签为 `NULL`，不会错误记为负类。

| 窗口 | 可完整观察 | 右删失 | 正例 | 负例 | 正例率 |
| --- | ---: | ---: | ---: | ---: | ---: |
{window_rows}

15分钟是主标签，其他窗口只用于敏感性分析。

## 3. 时间边界

- 当前时间戳发生的购买被排除；
- 严格晚于当前时点、恰好发生在窗口末端的购买计为正例；
- 标签查找不受会话边界限制；
- 数据末尾不足完整窗口的快照标记为右删失。

同一用户—商品—时间戳存在交易的预测快照：{_fmt(report['audit']['same_timestamp_checks']['snapshots_with_same_timestamp_purchase'])}

## 4. 不变量

| 检查 | 结果 |
| --- | --- |
{invariant_rows}

## 5. 输出

- 文件：`{report['output']}`
- 大小：{_fmt(report['output_size_mb'])} MB

`next_purchase_timestamp_ms`、`next_purchase_time_utc`、`milliseconds_to_next_purchase`、所有标签及观察期字段均包含未来信息，只能用于标签审计和训练目标，不能进入模型特征。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module3_label_report.json"
    markdown_path = report_dir / "module3_label_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/interim/events_sessionized.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/snapshots_labeled.parquet"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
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
        report = build_labels(
            args.input,
            args.output,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (LabelBuildError, FileNotFoundError, FileExistsError, ValueError, duckdb.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Status: {report['status']}")
    print(f"Labeled snapshots: {report['output']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
