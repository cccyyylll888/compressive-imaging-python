"""Rebuild the compact ``src`` compatibility launchers from the manifest.

The real implementations live in :mod:`cilib`.  The files under ``src`` keep
the book's original MATLAB filenames, so readers can find the matching Python
entry without duplicating algorithm code.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "PYTHON_MIGRATION_MANIFEST.csv"

# MATLAB's function name was not always identical to its filename.
PUBLIC_NAMES = {
    "local_sparsity": "local_sparsity",
    "GenerateSensitivityMap": "GenerateSensitivityMap",
    "Generate_radon_matrix": "Generate_radon_matrix",
    "LineMask": "LineMask",
    "cil_FISTA_solver": "cil_FISTA_solver",
    "cil_FISTA_solver_weighted": "cil_FISTA_solver_weighted",
    "cil_sph1_rect1": "sph1_rect1",
    "cil_sph1_rect2": "sph1_rect2",
    "cil_sph1_rect3": "sph1_rect3",
}


def _function_launcher(stem: str, implementation: str) -> str:
    """Return a small re-export module for one historical MATLAB function."""

    function = implementation.rsplit(".", 1)[-1]
    public_name = PUBLIC_NAMES.get(stem, stem)
    import_line = (
        f"from cilib import {function}"
        if function == public_name
        else f"from cilib import {function} as {public_name}"
    )
    return (
        f'"""Compatibility entry for the former ``{stem}.m`` function."""\n\n'
        f"{import_line}\n\n"
        f'__all__ = ["{public_name}"]\n'
    )


def _experiment_launcher(stem: str) -> str:
    """Return the command-line launcher for one book experiment."""

    return (
        f'"""Run the Python version of the book experiment ``{stem}``."""\n\n'
        "from cilib.experiments import legacy_experiment_main\n\n"
        'if __name__ == "__main__":\n'
        f'    legacy_experiment_main("{stem}")\n'
    )


def rebuild() -> int:
    """Regenerate every mapped ``src/*.py`` file and return the file count."""

    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    written = 0
    for row in rows:
        destination = ROOT / row["python_path"]
        if "src" not in destination.relative_to(ROOT).parts:
            continue

        stem = Path(row["matlab_path"]).stem
        if row["kind"] == "function":
            source = _function_launcher(stem, row["implementation"])
        else:
            source = _experiment_launcher(stem)

        destination.write_text(source, encoding="utf-8", newline="\n")
        written += 1
    return written


def main() -> None:
    """CLI entry point."""

    print(f"rebuilt {rebuild()} compact compatibility launchers")


if __name__ == "__main__":
    main()
