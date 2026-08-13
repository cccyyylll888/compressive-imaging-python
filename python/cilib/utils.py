"""Small numerical utilities ported from ``src/utils``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._indexing import as_index_array


def cil_scale_to_01(x: ArrayLike) -> NDArray:
    """Linearly scale an array into ``[0, 1]``.

    A constant input maps to zeros instead of producing MATLAB's NaNs.
    """

    values = np.asarray(x)
    minimum = np.min(values)
    span = np.max(values) - minimum
    if span == 0:
        return np.zeros_like(values, dtype=np.result_type(values, float))
    return (values - minimum) / span


def cil_clip_values(x: ArrayLike, a: float, b: float) -> NDArray:
    """Clip all values of *x* to the closed interval ``[a, b]``."""

    if a > b:
        raise ValueError("a must not exceed b")
    return np.clip(np.asarray(x), a, b)


def cil_compute_j0(vm: int) -> int:
    """Return the CIlib base wavelet level for *vm* vanishing moments."""

    if vm < 0:
        raise ValueError("vm must be nonnegative")
    j0 = 0
    while 2**j0 <= 2 * vm:
        j0 += 1
    return j0


def cil_gradient_isotropic(x: ArrayLike) -> tuple[NDArray, NDArray]:
    """Compute periodic forward differences and isotropic gradient magnitude."""

    image = np.asarray(x)
    dx1 = np.roll(image, -1, axis=0) - image
    dx2 = np.roll(image, -1, axis=1) - image
    gradient = dx1 + 1j * dx2
    magnitude = np.sqrt(np.abs(dx1) ** 2 + np.abs(dx2) ** 2)
    return gradient, magnitude


def cil_f1_linear(u: ArrayLike) -> NDArray:
    """Reorder FFT rows as ``0, -1, 1, -2, 2, ...``."""

    values = np.asarray(u)
    n = values.shape[0]
    if n % 2:
        raise ValueError("the first dimension must be even")
    output = np.empty_like(values)
    output[0::2, ...] = values[: n // 2, ...]
    output[1::2, ...] = values[: n // 2 - 1 : -1, ...]
    return output


def cil_f1_linear_inv(u: ArrayLike) -> NDArray:
    """Invert :func:`cil_f1_linear`."""

    values = np.asarray(u)
    n = values.shape[0]
    if n % 2:
        raise ValueError("the first dimension must be even")
    output = np.empty_like(values)
    output[: n // 2, ...] = values[0::2, ...]
    output[: n // 2 - 1 : -1, ...] = values[1::2, ...]
    return output


def cil_merge_structs(struct_a: Mapping[str, Any], struct_b: Mapping[str, Any]) -> dict[str, Any]:
    """Merge two dictionaries, preserving values from *struct_b* on conflict."""

    return {**struct_a, **struct_b}


def cil_get_wavedec_s(dim: int, nres: int) -> NDArray[np.int64]:
    """Create MATLAB's periodic 1-D ``wavedec`` bookkeeping sizes."""

    if not 0 <= nres <= dim:
        raise ValueError("nres must lie between 0 and dim")
    exponents = np.concatenate(([dim - nres], np.arange(dim - nres, dim + 1)))
    return np.power(2, exponents, dtype=np.int64)


def cil_get_wavedec2_s(dim: int, nres: int) -> NDArray[np.int64]:
    """Create MATLAB's periodic 2-D ``wavedec2`` bookkeeping matrix."""

    sizes = cil_get_wavedec_s(dim, nres)
    return np.column_stack((sizes, sizes))


def cil_generate_weights_2d(n: int, sparsities: ArrayLike) -> NDArray[np.float64]:
    """Generate per-level weights in MATLAB wavelet-coefficient ordering."""

    if n <= 0 or n & (n - 1):
        raise ValueError("n must be a positive power of two")
    local = np.asarray(sparsities, dtype=float).reshape(-1)
    if np.any(local <= 0):
        raise ValueError("sparsities must be strictly positive")
    r = int(np.log2(n))
    if len(local) > r:
        raise ValueError("too many sparsity levels for n")
    h = r - len(local)
    weights = np.ones(n * n, dtype=float)
    total = float(np.sum(local))
    start = 0
    for level, sparsity in enumerate(local, start=1):
        stop = 2 ** (h + level - 1)
        weights[start:stop] = total / np.sqrt(sparsity)
        start = stop
    return weights


def cil_validate_sample_args(image: ArrayLike, sigma: float, indices: ArrayLike) -> None:
    """Validate common reconstruction arguments, raising Python exceptions."""

    values = np.asarray(image)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("image must be a square two-dimensional array")
    n = values.shape[0]
    if n <= 0 or n & (n - 1):
        raise ValueError("image side length must be a power of two")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    as_index_array(indices, n * n)


def cil_bisection(
    function: Callable[[float], float],
    lower: float,
    upper: float,
    *,
    atol: float = 1e-8,
    max_iterations: int = 150,
) -> float:
    """Find a bracketed root using bisection."""

    f_lower = float(function(lower))
    f_upper = float(function(upper))
    if abs(f_lower) < atol:
        return float(lower)
    if abs(f_upper) < atol:
        return float(upper)
    if f_lower * f_upper > 0:
        raise ValueError(f"root is not bracketed: f(lower)={f_lower}, f(upper)={f_upper}")
    midpoint = (lower + upper) / 2
    for _ in range(max_iterations):
        midpoint = (lower + upper) / 2
        f_midpoint = float(function(midpoint))
        if abs(f_midpoint) < atol:
            break
        if f_midpoint * f_lower < 0:
            upper = midpoint
        else:
            lower = midpoint
            f_lower = f_midpoint
    return float(midpoint)
