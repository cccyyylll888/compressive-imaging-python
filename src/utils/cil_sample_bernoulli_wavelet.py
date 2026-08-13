"""Python compatibility entry for the former ``cil_sample_bernoulli_wavelet.m`` file."""

from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
from cilib import cil_sample_bernoulli_wavelet as cil_sample_bernoulli_wavelet

__all__ = ["cil_sample_bernoulli_wavelet"]
