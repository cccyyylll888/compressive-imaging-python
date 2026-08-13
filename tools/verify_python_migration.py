"""Audit that the historical CIlib source has a complete Python replacement."""

from __future__ import annotations

import csv
import runpy
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def verify() -> dict[str, int]:
    """Verify that every manifest entry resolves to runnable Python code."""
    matlab_files = list(ROOT.rglob("*.m"))
    if matlab_files:
        raise RuntimeError(
            f"MATLAB files remain: {[str(path.relative_to(ROOT)) for path in matlab_files[:10]]}"
        )
    manifest_path = ROOT / "PYTHON_MIGRATION_MANIFEST.csv"
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 201 or len({row["matlab_path"] for row in rows}) != 201:
        raise RuntimeError("migration manifest must contain 201 unique historical paths")
    missing = [row["python_path"] for row in rows if not (ROOT / row["python_path"]).is_file()]
    if missing:
        raise RuntimeError(f"missing Python destinations: {missing}")
    from cilib.experiments import experiment_names

    mapped_experiments = {
        Path(row["matlab_path"]).stem for row in rows if row["kind"] == "experiment"
    }
    if mapped_experiments != experiment_names():
        raise RuntimeError(
            "chapter experiment registry mismatch: "
            f"missing={sorted(mapped_experiments - experiment_names())}, "
            f"extra={sorted(experiment_names() - mapped_experiments)}"
        )
    python_files = [
        path
        for path in ROOT.rglob("*.py")
        if not any(part.startswith(".tmp") for part in path.relative_to(ROOT).parts)
    ]
    for path in python_files:
        with tokenize.open(path) as handle:
            compile(handle.read(), str(path), "exec")
    launchers = list((ROOT / "src").rglob("*.py"))
    for path in launchers:
        runpy.run_path(str(path), run_name="_cilib_migration_audit_")
    return {
        "manifest_entries": len(rows),
        "python_files": len(python_files),
        "launchers": len(launchers),
        "experiments": len(mapped_experiments),
    }


if __name__ == "__main__":
    result = verify()
    print(
        "Python migration verified: "
        f"{result['manifest_entries']} mapped historical files, "
        f"{result['experiments']} experiments, {result['launchers']} src launchers, "
        f"{result['python_files']} Python files, 0 MATLAB files."
    )
