"""Validate files staged for the public GitHub repository."""

from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".csv", ".parquet", ".zip", ".log", ".pem", ".key"}
FORBIDDEN_PARTS = {".venv", "__pycache__", ".idea", ".vscode", ".ipynb_checkpoints"}
REQUIRED_FILES = {
    ".gitattributes",
    ".gitignore",
    "README.md",
    "requirements.txt",
    "requirements-dev.txt",
    "configs/module8_lightgbm.json",
    "src/inference.py",
    "src/score_snapshots.py",
    "src/evaluate_final_test.py",
    "tests/test_inference.py",
    "docs/model_card.md",
    "docs/project_walkthrough.md",
    "docs/github_publish_guide.md",
    "reports/figures/top_k_business_value.png",
    "reports/figures/probability_calibration.png",
    "reports/figures/time_stability.png",
}
REQUIRED_BINARY_ATTRIBUTES = {
    "models/lightgbm_raw.txt": "unset",
    "models/probability_calibrator.joblib": "unset",
    "reports/figures/top_k_business_value.png": "unset",
    "reports/figures/probability_calibration.png": "unset",
    "reports/figures/time_stability.png": "unset",
}
MAX_GITHUB_FILE_BYTES = 95 * 1024 * 1024
REVIEW_LARGE_FILE_BYTES = 20 * 1024 * 1024


def _git_files(*arguments: str) -> list[str]:
    result = subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _git_text_attribute(relative: str) -> str:
    result = subprocess.run(
        ["git", "check-attr", "text", "--", relative],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.rstrip().rsplit(": ", maxsplit=1)[-1]


def main() -> int:
    try:
        staged = set(
            _git_files("diff", "--cached", "--name-only", "--diff-filter=ACMR")
        )
        tracked = set(_git_files("ls-files", "--cached"))
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: initialize Git and stage files before running this check: {exc}")
        return 2
    if not staged:
        print("ERROR: no staged files found. Run 'git add .' first.")
        return 2

    errors: list[str] = []
    warnings: list[str] = []
    for relative in sorted(tracked):
        path = ROOT / relative
        parts = set(Path(relative).parts)
        suffix = path.suffix.lower()
        if parts & FORBIDDEN_PARTS:
            errors.append(f"forbidden generated/private directory: {relative}")
        if suffix in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden public file type: {relative}")
        if relative.startswith("data/") and not relative.endswith("/.gitkeep"):
            errors.append(f"dataset must not be committed: {relative}")
        if path.is_file():
            size = path.stat().st_size
            if size >= MAX_GITHUB_FILE_BYTES:
                errors.append(f"file is too large for ordinary GitHub: {relative} ({size:,} bytes)")
            elif size >= REVIEW_LARGE_FILE_BYTES:
                warnings.append(f"review large file before publishing: {relative} ({size:,} bytes)")

    missing = sorted(REQUIRED_FILES - tracked)
    errors.extend(f"required public file is not staged/tracked: {name}" for name in missing)
    for relative, expected in REQUIRED_BINARY_ATTRIBUTES.items():
        if relative in tracked:
            actual = _git_text_attribute(relative)
            if actual != expected:
                errors.append(
                    f"exact-byte artifact must be marked -text in .gitattributes: "
                    f"{relative} (actual text attribute: {actual})"
                )
    for model in ("models/lightgbm_raw.txt", "models/probability_calibrator.joblib"):
        if model not in tracked:
            warnings.append(f"final model artifact is not included: {model}")
    for report in (
        "outputs/module10_final_test_report.json",
        "outputs/module11_inference_report.json",
    ):
        if report not in tracked:
            warnings.append(f"final machine-readable report is not included: {report}")

    print(f"Tracked files checked: {len(tracked)}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    if errors:
        print("Public repository check: FAIL")
        return 1
    print("Public repository check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
