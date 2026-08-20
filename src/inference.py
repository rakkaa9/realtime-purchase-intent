"""Reusable inference interface for the frozen purchase-intent model.

This module deliberately contains no training, label loading, metric selection,
or test-set logic. It accepts the same ordered feature vector used by module 8
and returns the probability of purchasing the current item within 15 minutes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import lightgbm
import numpy as np

try:
    from .calibrate_probabilities import apply_calibrator
    from .train_tree_model import RAW_FEATURE_COLUMNS
except ImportError:
    from calibrate_probabilities import apply_calibrator
    from train_tree_model import RAW_FEATURE_COLUMNS


class InferenceError(RuntimeError):
    """Raised when frozen model inference would be unsafe or inconsistent."""


def file_sha256(path: Path) -> str:
    """Return a stable SHA-256 fingerprint for a model artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_module8_reference(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing module 8 report: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    try:
        valid = (
            report["status"] == "PASS"
            and bool(report["all_invariants_passed"])
            and bool(report["selection"]["candidate_accepted_as_final_raw_model"])
        )
        candidate = str(report["selection"]["selected_candidate"])
        best_iteration = int(report["selection"]["selected_best_iteration"])
        feature_columns = list(report["feature_policy"]["feature_columns"])
    except (KeyError, TypeError, ValueError) as exc:
        raise InferenceError("Module 8 report is missing frozen-model metadata.") from exc
    if not valid:
        raise InferenceError("Module 8 report does not describe an accepted model.")
    if best_iteration < 1:
        raise InferenceError("Module 8 best iteration must be positive.")
    if feature_columns != RAW_FEATURE_COLUMNS:
        raise InferenceError("Module 8 report feature order does not match the code whitelist.")
    return {
        "candidate": candidate,
        "best_iteration": best_iteration,
        "feature_columns": feature_columns,
    }


def _load_calibrator(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing probability calibrator: {path}")
    bundle = joblib.load(path)
    required = {
        "selected_method",
        "estimator",
        "probability_clip_epsilon",
        "base_tree_model_sha256",
        "base_tree_candidate",
        "base_tree_best_iteration",
    }
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise InferenceError("Probability calibrator bundle is incomplete.")
    return bundle


@dataclass(frozen=True)
class FrozenModelMetadata:
    """Human-readable facts that identify the deployed frozen model."""

    candidate: str
    best_iteration: int
    calibration_method: str
    tree_model_sha256: str
    feature_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "best_iteration": self.best_iteration,
            "calibration_method": self.calibration_method,
            "tree_model_sha256": self.tree_model_sha256,
            "feature_count": self.feature_count,
        }


class PurchaseIntentModel:
    """Load and score the frozen LightGBM plus probability calibrator."""

    def __init__(
        self,
        booster: Any,
        calibrator: dict[str, Any],
        metadata: FrozenModelMetadata,
    ) -> None:
        self._booster = booster
        self._calibrator = calibrator
        self.metadata = metadata
        self.feature_names = tuple(RAW_FEATURE_COLUMNS)

    @classmethod
    def load(
        cls,
        tree_model_path: Path | str,
        calibrator_path: Path | str,
        module8_report_path: Path | str,
    ) -> "PurchaseIntentModel":
        """Load artifacts only after all fingerprints and schemas agree."""
        tree_model_path = Path(tree_model_path).resolve()
        calibrator_path = Path(calibrator_path).resolve()
        module8_report_path = Path(module8_report_path).resolve()
        if not tree_model_path.is_file():
            raise FileNotFoundError(f"Missing LightGBM model: {tree_model_path}")

        reference = _load_module8_reference(module8_report_path)
        calibrator = _load_calibrator(calibrator_path)
        tree_hash = file_sha256(tree_model_path)
        mismatches = {
            "tree_model_sha256": calibrator["base_tree_model_sha256"] != tree_hash,
            "candidate": calibrator["base_tree_candidate"] != reference["candidate"],
            "best_iteration": (
                int(calibrator["base_tree_best_iteration"])
                != reference["best_iteration"]
            ),
        }
        mismatches = {name: value for name, value in mismatches.items() if value}
        if mismatches:
            raise InferenceError(
                "Frozen model artifacts do not belong together: "
                + json.dumps(mismatches, ensure_ascii=False)
            )

        booster = lightgbm.Booster(model_file=str(tree_model_path))
        if list(booster.feature_name()) != RAW_FEATURE_COLUMNS:
            raise InferenceError("Saved LightGBM feature order does not match the whitelist.")
        metadata = FrozenModelMetadata(
            candidate=reference["candidate"],
            best_iteration=reference["best_iteration"],
            calibration_method=str(calibrator["selected_method"]),
            tree_model_sha256=tree_hash,
            feature_count=len(RAW_FEATURE_COLUMNS),
        )
        return cls(booster, calibrator, metadata)

    def predict_matrix(
        self,
        feature_matrix: np.ndarray,
        feature_names: Sequence[str],
    ) -> np.ndarray:
        """Score an ordered two-dimensional numeric feature matrix."""
        names = list(feature_names)
        if names != list(self.feature_names):
            raise InferenceError(
                "Inference feature order mismatch. "
                f"Expected {list(self.feature_names)}, got {names}."
            )
        matrix = np.asarray(feature_matrix, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("feature_matrix must be two-dimensional.")
        if matrix.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, got {matrix.shape[1]}."
            )
        if matrix.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if np.isinf(matrix).any():
            raise ValueError("Feature matrix contains infinite values.")

        raw_probability = np.asarray(
            self._booster.predict(
                matrix,
                num_iteration=self.metadata.best_iteration,
            ),
            dtype=np.float64,
        )
        if raw_probability.shape != (matrix.shape[0],):
            raise InferenceError("LightGBM returned an unexpected prediction shape.")
        final_probability = np.asarray(
            apply_calibrator(self._calibrator, raw_probability),
            dtype=np.float64,
        )
        if (
            final_probability.shape != (matrix.shape[0],)
            or not np.isfinite(final_probability).all()
            or np.any((final_probability < 0) | (final_probability > 1))
        ):
            raise InferenceError("Final model produced invalid probabilities.")
        return final_probability

    def predict_records(self, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
        """Score dictionaries keyed by the frozen raw feature names."""
        if not records:
            return np.empty(0, dtype=np.float64)
        rows: list[list[float]] = []
        for index, record in enumerate(records):
            missing = [name for name in self.feature_names if name not in record]
            if missing:
                raise InferenceError(
                    f"Record {index} is missing required features: {missing}."
                )
            row = [
                np.nan if record[name] is None else float(record[name])
                for name in self.feature_names
            ]
            rows.append(row)
        return self.predict_matrix(np.asarray(rows, dtype=np.float32), self.feature_names)
