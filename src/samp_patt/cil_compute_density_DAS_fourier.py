"""Python compatibility entry for the former ``cil_compute_density_DAS_fourier.m`` file."""

from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
from cilib import cil_compute_density_DAS_fourier as cil_compute_density_DAS_fourier

__all__ = ["cil_compute_density_DAS_fourier"]
