"""Python compatibility entry for the former ``local_sparsity.m`` file."""

from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
from cilib import cil_local_sparsity as local_sparsity

__all__ = ["local_sparsity"]
