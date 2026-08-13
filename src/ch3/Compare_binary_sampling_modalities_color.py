"""Run the Python version of the book experiment ``Compare_binary_sampling_modalities_color``."""

from pathlib import Path as _Path
import sys as _sys
_ROOT = next(parent for parent in _Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
_sys.path.insert(0, str(_ROOT / "python"))
from cilib.experiments import legacy_experiment_main

if __name__ == "__main__":
    legacy_experiment_main("Compare_binary_sampling_modalities_color")
