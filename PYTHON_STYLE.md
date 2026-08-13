# Python style used by CIlib

The rewrite keeps the mathematical layout of the original MATLAB code while
using normal Python syntax.

## Mapping from MATLAB

- Historical public names such as `cil_op_fourier_2d` are preserved.
- `mode=1` means the forward operator and `mode=0` means its adjoint.
- MATLAB linear indexing is represented by zero-based NumPy indices with
  `order="F"` when reshaping.
- Mathematical names remain recognisable: `n`, `m`, `idx`, `vm`, `nres`,
  `sigma`, and `density` correspond to `N`, `M`, `idx`, `vm`, `nres`,
  `sigma`, and `density` in the original scripts.
- A public function docstring states the model or purpose, then its important
  inputs and output when those are not obvious from the signature.

## Python simplifications

- Shared algorithms live only in `python/cilib`; the matching `src` files are
  intentionally tiny re-exports or experiment launchers.
- Functions return arrays instead of modifying a MATLAB workspace.
- Invalid input raises `ValueError` rather than printing an error and
  continuing.
- Random functions accept `rng=<seed or numpy.random.Generator>`.
- Comments explain formulas and indexing decisions, not syntax that is already
  clear from the code.

Format and check the repository with:

```powershell
python -m ruff format --check .
python -m ruff check .
python -m pytest -q
python tools/verify_python_migration.py
```
