"""Batch-score feature snapshots with the frozen module 11 inference model."""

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
import lightgbm
import numpy as np

try:
    from .inference import InferenceError, PurchaseIntentModel
    from .train_tree_model import EXPECTED_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS
except ImportError:
    from inference import InferenceError, PurchaseIntentModel
    from train_tree_model import EXPECTED_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS


OUTPUT_COLUMNS = [
    "snapshot_id",
    "timestamp_ms",
    "visitorid",
    "itemid",
    "purchase_probability_15m",
    "calibration_method",
]


class BatchScoringError(RuntimeError):
    """Raised when a batch cannot be scored without corrupting the contract."""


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


def _validate_source(
    connection: duckdb.DuckDBPyConnection,
    limit: int | None,
) -> dict[str, Any]:
    columns = _columns(connection, "inference_features")
    if columns != EXPECTED_FEATURE_COLUMNS:
        raise BatchScoringError(
            "Inference input schema mismatch. "
            f"Expected {EXPECTED_FEATURE_COLUMNS}, got {columns}."
        )
    checks = _fetch_one_dict(
        connection,
        """
        SELECT
            COUNT(*)::BIGINT AS source_rows,
            COUNT(DISTINCT snapshot_id)::BIGINT AS unique_snapshot_ids,
            COUNT(*) FILTER (WHERE snapshot_id IS NULL)::BIGINT AS null_snapshot_ids,
            COUNT(*) FILTER (WHERE timestamp_ms IS NULL)::BIGINT AS null_timestamps,
            COUNT(*) FILTER (WHERE visitorid IS NULL)::BIGINT AS null_visitor_ids,
            COUNT(*) FILTER (WHERE itemid IS NULL)::BIGINT AS null_item_ids
        FROM inference_features
        """,
    )
    invalid = {
        "empty_source": checks["source_rows"] == 0,
        "duplicate_snapshot_ids": checks["source_rows"] - checks["unique_snapshot_ids"],
        "null_snapshot_ids": checks["null_snapshot_ids"],
        "null_timestamps": checks["null_timestamps"],
        "null_visitor_ids": checks["null_visitor_ids"],
        "null_item_ids": checks["null_item_ids"],
    }
    invalid = {name: value for name, value in invalid.items() if value}
    if invalid:
        raise BatchScoringError(
            "Inference input failed validation: "
            + json.dumps(invalid, ensure_ascii=False)
        )
    checks["requested_limit"] = limit
    checks["rows_to_score"] = (
        checks["source_rows"] if limit is None else min(limit, checks["source_rows"])
    )
    checks["columns"] = columns
    return checks


def _feature_select_sql() -> str:
    return ", ".join(
        f"CAST({column} AS DOUBLE) AS {column}" for column in RAW_FEATURE_COLUMNS
    )


def _write_scored_output(
    connection: duckdb.DuckDBPyConnection,
    model: PurchaseIntentModel,
    output_path: Path,
    expected_rows: int,
    batch_size: int,
    limit: int | None,
) -> tuple[dict[str, Any], float]:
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
    limit_sql = "" if limit is None else f"LIMIT {limit}"
    prediction_seconds = 0.0
    written_rows = 0
    try:
        cursor = connection.execute(
            f"""
            SELECT
                snapshot_id,
                timestamp_ms,
                visitorid,
                itemid,
                {_feature_select_sql()}
            FROM inference_features
            ORDER BY snapshot_id
            {limit_sql}
            """
        )
        with os.fdopen(csv_descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(OUTPUT_COLUMNS)
            while True:
                rows = cursor.fetchmany(batch_size)
                if not rows:
                    break
                values = np.asarray(rows, dtype=np.float64)
                identifiers = values[:, :4].astype(np.int64)
                feature_matrix = values[:, 4:].astype(np.float32)
                started = time.perf_counter()
                probabilities = model.predict_matrix(feature_matrix, RAW_FEATURE_COLUMNS)
                prediction_seconds += time.perf_counter() - started
                writer.writerows(
                    zip(
                        identifiers[:, 0],
                        identifiers[:, 1],
                        identifiers[:, 2],
                        identifiers[:, 3],
                        probabilities,
                        [model.metadata.calibration_method] * len(probabilities),
                        strict=True,
                    )
                )
                written_rows += len(probabilities)
        if written_rows != expected_rows:
            raise BatchScoringError(
                f"Expected to score {expected_rows} rows, wrote {written_rows}."
            )

        connection.execute(
            f"""
            COPY (
                SELECT
                    snapshot_id::BIGINT AS snapshot_id,
                    timestamp_ms::BIGINT AS timestamp_ms,
                    visitorid::BIGINT AS visitorid,
                    itemid::BIGINT AS itemid,
                    purchase_probability_15m::DOUBLE
                        AS purchase_probability_15m,
                    calibration_method::VARCHAR AS calibration_method
                FROM read_csv_auto({_sql_string(csv_path.as_posix())}, header = true)
                ORDER BY snapshot_id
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
                    WHERE purchase_probability_15m IS NULL
                       OR NOT isfinite(purchase_probability_15m)
                       OR purchase_probability_15m < 0
                       OR purchase_probability_15m > 1
                )::BIGINT AS invalid_probabilities,
                MIN(purchase_probability_15m)::DOUBLE AS minimum_probability,
                AVG(purchase_probability_15m)::DOUBLE AS mean_probability,
                QUANTILE_CONT(purchase_probability_15m, 0.50)::DOUBLE
                    AS median_probability,
                QUANTILE_CONT(purchase_probability_15m, 0.90)::DOUBLE
                    AS probability_p90,
                QUANTILE_CONT(purchase_probability_15m, 0.99)::DOUBLE
                    AS probability_p99,
                MAX(purchase_probability_15m)::DOUBLE AS maximum_probability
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
            checks["rows"] != expected_rows
            or checks["unique_snapshot_ids"] != expected_rows
            or checks["invalid_probabilities"]
            or checks["columns"] != OUTPUT_COLUMNS
        ):
            raise BatchScoringError(
                "Scored output failed validation: "
                + json.dumps(checks, ensure_ascii=False)
            )
        os.replace(parquet_path, output_path)
        return checks, prediction_seconds
    finally:
        if csv_path.exists():
            csv_path.unlink()
        if parquet_path.exists():
            parquet_path.unlink()


def score_snapshots(
    input_path: Path,
    output_path: Path,
    tree_model_path: Path,
    calibrator_path: Path,
    module8_report_path: Path,
    *,
    batch_size: int = 50_000,
    limit: int | None = None,
    memory_limit: str = "2GB",
    threads: int | None = None,
    temp_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate, score, and atomically write feature snapshots."""
    started_at = time.perf_counter()
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    tree_model_path = tree_model_path.resolve()
    calibrator_path = calibrator_path.resolve()
    module8_report_path = module8_report_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing inference input: {input_path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Inference output already exists. Use --overwrite to replace: {output_path}"
        )
    if batch_size < 100:
        raise ValueError("batch_size must be at least 100.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when supplied.")
    if not re.fullmatch(r"[1-9][0-9]*(?:MB|GB)", memory_limit.upper()):
        raise ValueError("memory_limit must look like '512MB' or '2GB'.")
    if threads is None:
        threads = max(1, min(8, os.cpu_count() or 1))
    if threads < 1:
        raise ValueError("threads must be at least 1.")
    if temp_dir is None:
        temp_dir = input_path.parent.parent / "interim" / "duckdb_temp"
    temp_dir = temp_dir.resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading and validating frozen model artifacts ...", flush=True)
    model = PurchaseIntentModel.load(
        tree_model_path, calibrator_path, module8_report_path
    )
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"SET memory_limit = {_sql_string(memory_limit.upper())}")
        connection.execute(f"SET threads = {threads}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET temp_directory = {_sql_string(temp_dir.as_posix())}")
        connection.execute(
            f"CREATE TEMP VIEW inference_features AS SELECT * FROM read_parquet({_sql_string(input_path.as_posix())})"
        )
        print("[2/4] Validating inference feature contract ...", flush=True)
        source_checks = _validate_source(connection, limit)
        print("[3/4] Scoring snapshots in bounded batches ...", flush=True)
        output_checks, prediction_seconds = _write_scored_output(
            connection,
            model,
            output_path,
            source_checks["rows_to_score"],
            batch_size,
            limit,
        )
        print("[4/4] Auditing reusable inference output ...", flush=True)
    finally:
        connection.close()

    invariants = {
        "input_schema_matches_training_contract": (
            source_checks["columns"] == EXPECTED_FEATURE_COLUMNS
        ),
        "requested_rows_all_scored": (
            output_checks["rows"] == source_checks["rows_to_score"]
        ),
        "one_probability_per_snapshot": (
            output_checks["rows"] == output_checks["unique_snapshot_ids"]
        ),
        "probabilities_are_finite_and_bounded": (
            output_checks["invalid_probabilities"] == 0
        ),
        "output_schema_matches_contract": output_checks["columns"] == OUTPUT_COLUMNS,
        "no_labels_loaded": True,
        "no_training_or_metric_selection_performed": True,
    }
    elapsed_seconds = time.perf_counter() - started_at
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
            "batch_size": batch_size,
            "limit": limit,
            "memory_limit": memory_limit.upper(),
            "threads": threads,
        },
        "model": model.metadata.as_dict(),
        "inputs": {
            "feature_snapshots": str(input_path),
            "tree_model": str(tree_model_path),
            "calibrator": str(calibrator_path),
            "module8_report": str(module8_report_path),
        },
        "outputs": {"scored_snapshots": str(output_path)},
        "source_checks": source_checks,
        "output_checks": output_checks,
        "performance": {
            "prediction_seconds": prediction_seconds,
            "prediction_rows_per_second": (
                output_checks["rows"] / prediction_seconds
                if prediction_seconds > 0
                else None
            ),
            "end_to_end_seconds": elapsed_seconds,
            "scope_note": "offline batch scoring, excluding feature construction",
        },
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
    }
    if not report["all_invariants_passed"]:
        raise BatchScoringError(
            "Module 11 inference invariants failed: "
            + json.dumps(invariants, ensure_ascii=False)
        )
    return _json_safe(report)


def render_markdown(report: dict[str, Any]) -> str:
    model = report["model"]
    checks = report["output_checks"]
    return f"""# 模块 11：批量推理报告

状态：**{report['status']}**

## 冻结模型

- 候选：`{model['candidate']}`
- 迭代轮数：{model['best_iteration']}
- 概率校准：`{model['calibration_method']}`
- 特征数：{model['feature_count']}
- 模型SHA-256：`{model['tree_model_sha256']}`

## 推理结果

- 输入总行数：{report['source_checks']['source_rows']:,}
- 实际评分行数：{checks['rows']:,}
- 平均预测概率：{checks['mean_probability']:.6%}
- 中位数预测概率：{checks['median_probability']:.6%}
- P90预测概率：{checks['probability_p90']:.6%}
- P99预测概率：{checks['probability_p99']:.6%}
- 最小/最大概率：{checks['minimum_probability']:.6%} / {checks['maximum_probability']:.6%}
- 纯模型预测耗时：{report['performance']['prediction_seconds']:.3f}秒

本模块不读取标签、不计算模型指标，也不执行训练或模型选择。输入必须是已经按照模块4和模块5规则构造好的时点特征。
"""


def write_report(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "module11_inference_report.json"
    markdown_path = report_dir / "module11_inference_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/inference_probabilities.parquet"),
    )
    parser.add_argument("--tree-model", type=Path, default=Path("models/lightgbm_raw.txt"))
    parser.add_argument(
        "--calibrator",
        type=Path,
        default=Path("models/probability_calibrator.joblib"),
    )
    parser.add_argument(
        "--module8-report",
        type=Path,
        default=Path("outputs/module8_tree_report.json"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--memory-limit", default="2GB")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = score_snapshots(
            args.input,
            args.output,
            args.tree_model,
            args.calibrator,
            args.module8_report,
            batch_size=args.batch_size,
            limit=args.limit,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            overwrite=args.overwrite,
        )
        json_path, markdown_path = write_report(report, args.report_dir.resolve())
    except (
        BatchScoringError,
        InferenceError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
        json.JSONDecodeError,
        duckdb.Error,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Status: {report['status']}")
    print(f"Rows scored: {report['output_checks']['rows']:,}")
    print(f"Output: {report['outputs']['scored_snapshots']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
