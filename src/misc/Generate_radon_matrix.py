"""Python entry for the historical algebraic Radon-matrix generator."""

from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
from cilib import generate_radon_matrix as Generate_radon_matrix

__all__ = ["Generate_radon_matrix"]
