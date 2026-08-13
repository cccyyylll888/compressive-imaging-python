"""Python compatibility entry for the former ``fdct_wrapping_vector2cell.m`` file."""

from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
from cilib import fdct_wrapping_vector2cell as fdct_wrapping_vector2cell

__all__ = ["fdct_wrapping_vector2cell"]
