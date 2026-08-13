"""Generate one-to-one Python launchers for the historical MATLAB layout.

The substantive implementations live in ``python/cilib``.  Keeping matching
paths under ``src`` makes the migration auditable and preserves the filenames
used throughout the book.  This generator is deterministic and can be rerun.
"""

from __future__ import annotations

import csv
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
FUNCTION_PATTERN = re.compile(r"^\s*function\s+(?:\[[^]]*\]|\w+)\s*=\s*(\w+)|^\s*function\s+(\w+)\s*\(", re.MULTILINE)

ALIASES = {
    "local_sparsity": ("cilib", "cil_local_sparsity", "local_sparsity"),
    "GenerateSensitivityMap": ("cilib", "generate_sensitivity_map", "GenerateSensitivityMap"),
    "Generate_radon_matrix": ("cilib", "generate_radon_matrix", "Generate_radon_matrix"),
    "LineMask": ("cilib", "line_mask", "LineMask"),
    "cil_FISTA_solver": ("cilib", "cil_fista_solver", "cil_FISTA_solver"),
    "cil_FISTA_solver_weighted": ("cilib", "cil_fista_solver_weighted", "cil_FISTA_solver_weighted"),
    "cil_sph1_rect1": ("cilib", "cil_sph1_rect1", "sph1_rect1"),
    "cil_sph1_rect2": ("cilib", "cil_sph1_rect2", "sph1_rect2"),
    "cil_sph1_rect3": ("cilib", "cil_sph1_rect3", "sph1_rect3"),
}


BOOTSTRAP = '''from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
'''


def classify(path: Path, source: str) -> tuple[str, str | None]:
    stem = path.stem
    if stem in ALIASES:
        return "function", ALIASES[stem][2]
    if path.parts[-2].startswith("ch") or "configs" in path.parts:
        match = FUNCTION_PATTERN.search(source)
        if match:
            return "function", (match.group(1) or match.group(2))
        return "experiment", stem
    if path.parts[-2] == "samp_patt" and stem.startswith("Show_"):
        return "experiment", stem
    match = FUNCTION_PATTERN.search(source)
    if match:
        return "function", (match.group(1) or match.group(2))
    return "script", stem


def function_launcher(stem: str, public_name: str | None) -> tuple[str, str]:
    module, implementation, exposed = ALIASES.get(stem, ("cilib", stem, public_name or stem))
    text = (
        f'"""Python compatibility entry for the former ``{stem}.m`` file."""\n\n'
        + BOOTSTRAP
        + f"from {module} import {implementation} as {exposed}\n\n"
        + f'__all__ = ["{exposed}"]\n'
    )
    return text, f"{module}.{implementation}"


def experiment_launcher(stem: str) -> tuple[str, str]:
    text = (
        f'"""Run the Python version of the book experiment ``{stem}``."""\n\n'
        + BOOTSTRAP
        + "from cilib.experiments import legacy_experiment_main\n\n"
        + "if __name__ == \"__main__\":\n"
        + f'    legacy_experiment_main("{stem}")\n'
    )
    return text, f"cilib.experiments.run_legacy_experiment('{stem}')"


def main() -> None:
    matlab_files = sorted(ROOT.rglob("*.m"))
    if not matlab_files:
        raise RuntimeError("no MATLAB sources found; the completed migration manifest is left unchanged")
    rows: list[dict[str, str]] = []
    for matlab_path in matlab_files:
        relative = matlab_path.relative_to(ROOT)
        if relative.as_posix() in {"install_cilib.m", "etc/set_defaults.m"}:
            python_relative = relative.with_suffix(".py")
            rows.append({
                "matlab_path": relative.as_posix(), "python_path": python_relative.as_posix(),
                "kind": "installer" if relative.name.startswith("install") else "configuration",
                "implementation": python_relative.as_posix(),
            })
            continue
        source = matlab_path.read_text(encoding="utf-8", errors="replace")
        kind, public_name = classify(relative, source)
        python_relative = relative.with_suffix(".py")
        if kind == "experiment":
            launcher, implementation = experiment_launcher(relative.stem)
        elif kind == "function":
            launcher, implementation = function_launcher(relative.stem, public_name)
        else:
            launcher, implementation = experiment_launcher(relative.stem)
            kind = "experiment"
        destination = ROOT / python_relative
        destination.write_text(launcher, encoding="utf-8", newline="\n")
        rows.append({
            "matlab_path": relative.as_posix(), "python_path": python_relative.as_posix(),
            "kind": kind, "implementation": implementation,
        })
    manifest = ROOT / "PYTHON_MIGRATION_MANIFEST.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("matlab_path", "python_path", "kind", "implementation"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"generated {len(rows)} migration entries")


if __name__ == "__main__":
    main()
