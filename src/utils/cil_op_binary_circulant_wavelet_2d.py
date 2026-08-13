"""Python compatibility entry for the former ``cil_op_binary_circulant_wavelet_2d.m`` file."""

from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
from cilib import cil_op_binary_circulant_wavelet_2d as cil_op_binary_circulant_wavelet_2d

__all__ = ["cil_op_binary_circulant_wavelet_2d"]
