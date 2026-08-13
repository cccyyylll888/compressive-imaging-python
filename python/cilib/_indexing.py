"""Index conversion helpers used by the MATLAB-compatible API."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def as_index_array(indices: ArrayLike, size: int | None = None) -> NDArray[np.intp]:
    """Return validated zero-based linear indices.

    CIlib's Python port uses Python's zero-based indices, but preserves MATLAB's
    column-major linearisation.  Use :func:`linear_indices` and
    :func:`unravel_indices` instead of assuming C-order flattening.
    """

    values = np.asarray(indices)
    if not np.issubdtype(values.dtype, np.integer):
        if not np.all(np.equal(values, np.floor(values))):
            raise TypeError("indices must be integers")
    result = values.astype(np.intp, copy=False).reshape(-1)
    if np.any(result < 0):
        raise ValueError("indices must be nonnegative")
    if size is not None and np.any(result >= size):
        raise ValueError("indices exceed the array dimensions")
    return result


def linear_indices(rows: ArrayLike, cols: ArrayLike, shape: tuple[int, int]) -> NDArray[np.intp]:
    """Convert zero-based row/column coordinates to MATLAB-order indices."""

    return np.ravel_multi_index((rows, cols), shape, order="F")


def unravel_indices(
    indices: ArrayLike, shape: tuple[int, int]
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Convert zero-based MATLAB-order indices to row/column coordinates."""

    idx = as_index_array(indices, int(np.prod(shape)))
    rows, cols = np.unravel_index(idx, shape, order="F")
    return np.asarray(rows, dtype=np.intp), np.asarray(cols, dtype=np.intp)


def flatten_f(array: ArrayLike) -> NDArray:
    """Flatten an array using MATLAB/Fortran ordering."""

    return np.asarray(array).reshape(-1, order="F")


def reshape_f(array: ArrayLike, shape: tuple[int, ...]) -> NDArray:
    """Reshape an array using MATLAB/Fortran ordering."""

    return np.asarray(array).reshape(shape, order="F")
