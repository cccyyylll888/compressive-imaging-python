"""Python compatibility entry for the former ``fdct_wrapping_create_vector.m`` file."""

from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
from cilib import fdct_wrapping_create_vector as fdct_wrapping_create_vector

__all__ = ["fdct_wrapping_create_vector"]
