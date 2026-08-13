# CIlib Python rewrite

CIlib has been rewritten as a Python package.  There are no MATLAB source
files or MATLAB runtime dependencies in the repository.

## Install

```powershell
python -m pip install -e ".[test]"
python install_cilib.py
```

Required libraries are NumPy, SciPy, PyWavelets, Matplotlib and Pillow.

## Quick example

```python
import numpy as np
from cilib import cil_op_fourier_2d, cil_spf2_power_law

n = 64
image = np.zeros((n, n))
image[20:44, 24:40] = 1
indices, pattern = cil_spf2_power_law(n, n * n // 4, 1.0, rng=7)
measurements = cil_op_fourier_2d(image.reshape(-1, order="F"), 1, n, indices)
backprojection = cil_op_fourier_2d(measurements, 0, n, indices)
print(pattern, measurements.shape, backprojection.shape)
```

## Run a book experiment

The same historical names are kept as Python launchers.  For example:

```powershell
python src/ch15/Show_DAS_vs_DIS.py --size 128 --output-dir outputs
python src/ch3/Compare_wavelet_TV.py --image data/brain.png --output-dir outputs
```

Every launcher supports `--size`, `--seed`, `--output-dir`, and an optional
`--image`.  A built-in phantom is used when no image is supplied.

## Conventions

- Linear indices are zero-based.
- Matrix linearisation uses column-major (`order="F"`) order to preserve the
  original formulas.
- `operator(x, 1)` is the forward map and `operator(y, 0)` is its adjoint.
- Randomised algorithms accept `rng=<seed or numpy.random.Generator>`.
- Periodic Daubechies transforms use PyWavelets `periodization` mode.

## Layout

- `python/cilib/sampling.py`: all Fourier/Walsh sampling patterns, DAS/DIS and
  local-sparsity allocation.
- `python/cilib/operators.py`: Fourier, Walsh, convolution, wavelet,
  directional-frame and Radon operators.
- `python/cilib/solvers.py`: FISTA, weighted FISTA, BPDN and TV solvers.
- `python/cilib/frames.py`: native curvelet-style and shearlet-style frames.
- `python/cilib/continuous.py`: continuous Fourier-wavelet and scaling spaces.
- `python/cilib/reconstruction.py`: all sensing/reconstruction workflows.
- `python/cilib/imaging.py`, `python/cilib/misc.py`: Radon, MRI and image tools.
- `python/cilib/experiments.py`: implementations shared by chapter launchers.
- `src/`: one-to-one same-named Python compatibility and experiment files.
- `PYTHON_MIGRATION_MANIFEST.csv`: historical source-to-Python mapping.

## Verify

```powershell
python -m pytest -q
python tools/verify_python_migration.py
```

See `PORTING_STATUS.md` for the documented numerical substitutions for the
original external MATLAB toolboxes.
