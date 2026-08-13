# Python migration status

The source migration is complete: every one of the 201 historical MATLAB
files is represented by a Python implementation or launcher, and the working
tree contains no `.m` source.  The auditable one-to-one mapping is in
`PYTHON_MIGRATION_MANIFEST.csv`.

## Implemented algorithm families

| Historical area | Python implementation |
|---|---|
| Utility, bookkeeping, scaling and validation routines | `cilib.utils`, `cilib.misc` |
| FISTA, weighted FISTA, BPDN and TV reconstruction | `cilib.solvers` |
| Uniform, exponential, power-law, shape, line, spiral, DAS and DIS patterns | `cilib.sampling` |
| Fourier, Walsh, convolution, dense and algebraic Radon operators | `cilib.operators` |
| Periodic and boundary-adapted wavelet algorithms | `cilib.wavelets`, `cilib.continuous` |
| Continuous Fourier-wavelet sampling | `cilib.continuous` |
| Curvelet and shearlet workflows | `cilib.frames`, `cilib.operators`, `cilib.reconstruction` |
| MRI sensitivity, Fourier line masks and discrete/analytic Radon tools | `cilib.misc`, `cilib.imaging` |
| All chapter and sampling-pattern scripts | same-named `.py` launchers under `src/`, backed by `cilib.experiments` |

## Numerical backend substitutions

Several original files were thin calls into separately distributed MATLAB
toolboxes.  The Python rewrite is self-contained and uses these documented
substitutions:

- SPGL1 calls are implemented by the native Pareto/BPDN solver.
- NESTA TV calls are implemented by accelerated proximal TV reconstruction.
- CurveLab and ShearLab calls use native polar-wedge and cone-adapted Parseval
  directional frames.  Their reconstruction semantics match the algorithms,
  but coefficient arrays are not binary-compatible with CurveLab/ShearLab.
- ShearletReweighting/TGV is replaced by an iterative shearlet/TV reweighted
  scheme; it does not reproduce the third-party solver's iteration trace.
- CDJV boundary helpers are replaced by numerically sampled and
  orthogonalised boundary scaling functions.

These substitutions remove all MATLAB dependencies while keeping every
workflow runnable.  Tests check round trips, exact sample counts, solver
behaviour and complex forward/adjoint inner-product identities.

## Book data and unpublished material

The upstream repository describes itself as reproducing *most* book figures,
not every figure, and its large companion image dataset remains a separate
download.  The Python launchers accept `--image`; without it they run on a
built-in analytic Shepp-Logan phantom.  Where the original repository did not
contain a script, this rewrite cannot recover unpublished author code.
