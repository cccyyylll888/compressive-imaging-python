"""Python compatibility entry for the former ``cil_spf2_circle_old.m`` file."""

from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
from cilib import cil_spf2_circle_old as cil_spf2_circle

__all__ = ["cil_spf2_circle"]
