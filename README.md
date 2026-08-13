# CIlib — Compressive Imaging in Python

This is a complete Python rewrite of Vegard Antun's CIlib companion repository
for *Compressive Imaging: Structure, Sampling, Learning* by Ben Adcock and
Anders C. Hansen.  All historical source paths have Python counterparts and no
MATLAB code is required.

The upstream project is intended to reproduce **most**, rather than all, of
the figures in the book.  This rewrite preserves that scope: it implements all
algorithms and scripts that were actually present in the repository, and adds
runnable phantom-based fallbacks when the separate book image data is absent.

## Get started

```powershell
python -m pip install -e ".[test]"
python install_cilib.py
python examples/quickstart.py
python -m pytest -q
```

Run a chapter experiment by its original name:

```powershell
python src/ch15/Show_DAS_vs_DIS.py --size 128 --output-dir outputs
```

Use your copy of the companion image data with `--image path/to/image.png`.
The original 347 MB dataset is not embedded in this repository.

## What is included

- Fourier, Walsh-Hadamard, Gaussian, Bernoulli, circulant and scrambled sensing
- uniform, multilevel, power-law, exponential, radial, spiral, DAS and DIS patterns
- periodic and boundary-adapted Daubechies transforms
- FISTA, weighted FISTA, BPDN and total-variation reconstruction
- native curvelet-style and shearlet-style directional Parseval frames
- continuous Fourier-wavelet sampling and scaling matrices
- analytic/discrete Radon transforms, algebraic Radon matrices and MRI coil maps
- same-named Python launchers for every historical chapter/configuration script

Implementation details are in [PYTHON_PORT.md](PYTHON_PORT.md), numerical
backend substitutions in [PORTING_STATUS.md](PORTING_STATUS.md), and the exact
201-file mapping in [PYTHON_MIGRATION_MANIFEST.csv](PYTHON_MIGRATION_MANIFEST.csv).
The MATLAB-to-Python naming and comment conventions are documented in
[PYTHON_STYLE.md](PYTHON_STYLE.md).

## Citation and license

```bibtex
@book{adcock2020compressive,
  author    = {Ben Adcock and Anders C. Hansen},
  publisher = {Cambridge University Press},
  title     = {Compressive Imaging: Structure, Sampling, Learning},
  year      = {2020}
}

@misc{CIlib,
  author = {Vegard Antun},
  year   = {2020},
  title  = {{CI}lib -- A software library for compressive imaging},
  note   = {https://github.com/vegarant/cilib}
}
```

The original GPL-3.0 license remains in effect.  Historical credits and file
provenance remain available through Git history and the migration manifest.
