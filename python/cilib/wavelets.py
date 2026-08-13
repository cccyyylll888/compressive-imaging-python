"""Periodic two-dimensional wavelet helpers.

PyWavelets is imported lazily so Fourier and sampling functionality remains
usable with only NumPy and SciPy installed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _pywt():
    try:
        import pywt
    except ImportError as error:  # pragma: no cover - depends on optional install
        raise ImportError(
            "wavelet functionality requires `pip install cilib-python[wavelets]`"
        ) from error
    return pywt


def _validate(n: int, nres: int) -> None:
    if n <= 0 or n & (n - 1):
        raise ValueError("image side length must be a positive power of two")
    if not 0 <= nres <= int(np.log2(n)):
        raise ValueError("nres is outside the valid range")


def wavelet_decompose2(image: ArrayLike, nres: int, wave_name: str = "db4") -> NDArray:
    """Return periodic 2-D coefficients in MATLAB ``wavedec2`` ordering."""

    values = np.asarray(image)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("image must be square")
    _validate(values.shape[0], nres)
    coefficients = _pywt().wavedec2(values, wave_name, mode="periodization", level=nres)
    flat = [np.asarray(coefficients[0]).reshape(-1, order="F")]
    for horizontal, vertical, diagonal in coefficients[1:]:
        flat.extend(
            np.asarray(detail).reshape(-1, order="F") for detail in (horizontal, vertical, diagonal)
        )
    return np.concatenate(flat)


def wavelet_reconstruct2(
    coefficients: ArrayLike, n: int, nres: int, wave_name: str = "db4"
) -> NDArray:
    """Invert :func:`wavelet_decompose2`."""

    _validate(n, nres)
    values = np.asarray(coefficients).reshape(-1)
    if len(values) != n * n:
        raise ValueError("coefficient vector must contain n**2 entries")
    coarse_side = n // (2**nres)
    offset = coarse_side * coarse_side
    approximation = values[:offset].reshape((coarse_side, coarse_side), order="F")
    details = []
    side = coarse_side
    for _ in range(nres):
        size = side * side
        level = tuple(
            values[offset + k * size : offset + (k + 1) * size].reshape((side, side), order="F")
            for k in range(3)
        )
        details.append(level)
        offset += 3 * size
        side *= 2
    reconstructed = _pywt().waverec2([approximation, *details], wave_name, mode="periodization")
    return np.asarray(reconstructed)[:n, :n]


def cil_op_wavelet_2d(
    x: ArrayLike, mode: int | str, n: int, nres: int, wave_name: str = "db4"
) -> NDArray:
    """Apply the periodic 2-D DWT (forward) or its inverse."""

    values = np.asarray(x)
    forward = mode == 1 or (isinstance(mode, str) and mode.lower() in {"notransp", "forward"})
    if forward:
        if values.size != n * n:
            raise ValueError("forward input must contain n**2 entries")
        image = values.reshape((n, n), order="F")
        return wavelet_decompose2(image, nres, wave_name)
    return wavelet_reconstruct2(values, n, nres, wave_name).reshape(-1, order="F")


def cil_compute_best_s_term_approx(
    image: ArrayLike, sparsity: int, vm: int, nres: int | None = None
) -> tuple[NDArray, NDArray[np.int64]]:
    """Keep the largest wavelet coefficients and tally per-level sparsity."""

    values = np.asarray(image)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("image must be square")
    n = values.shape[0]
    if nres is None:
        nres = int(np.log2(n))
    coefficients = wavelet_decompose2(values, nres, f"db{vm}")
    if not 0 <= sparsity <= len(coefficients):
        raise ValueError("sparsity must lie between 0 and n**2")
    selected = (
        np.argpartition(np.abs(coefficients), -sparsity)[-sparsity:]
        if sparsity
        else np.empty(0, dtype=int)
    )
    sparse = np.zeros_like(coefficients)
    sparse[selected] = coefficients[selected]
    coarse_side = n // (2**nres)
    counts = []
    start = 0
    stop = 4 * coarse_side**2
    for level in range(nres):
        if level:
            start = stop
            stop += 3 * (coarse_side * 2**level) ** 2
        counts.append(np.count_nonzero(np.abs(sparse[start:stop]) > 1e-12))
    return wavelet_reconstruct2(sparse, n, nres, f"db{vm}"), np.asarray(counts, dtype=np.int64)


def cil_compute_sparsity_of_image(
    image: ArrayLike, vm: int, nres: int | None = None, epsilon: float = 0.1
) -> NDArray[np.int64]:
    """Count significant coefficients at each periodic wavelet scale."""

    values = np.asarray(image)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("image must be square and grayscale")
    minimum, maximum = np.min(values), np.max(values)
    scaled = (
        np.zeros_like(values, dtype=float)
        if maximum == minimum
        else (values - minimum) / (maximum - minimum)
    )
    n = values.shape[0]
    if nres is None:
        nres = int(np.log2(n))
    coefficients = wavelet_decompose2(scaled, nres, f"db{vm}")
    coarse_side = n // (2**nres)
    counts = np.zeros(nres, dtype=np.int64)
    start = 0
    for level in range(nres):
        side = coarse_side * 2**level
        stop = 4 * coarse_side**2 if level == 0 else start + 3 * side**2
        counts[level] = np.count_nonzero(np.abs(coefficients[start:stop]) > epsilon)
        start = stop
    return counts


def cil_flip_wavelet_2d_in_levels(coefficients: ArrayLike, bookkeeping: ArrayLike) -> NDArray:
    """Reverse coefficient order independently inside every wavelet band."""

    values = np.asarray(coefficients).reshape(-1)
    sizes = np.asarray(bookkeeping, dtype=int)
    if sizes.ndim != 2 or sizes.shape[1] != 2:
        raise ValueError("bookkeeping must be an (levels+2, 2) matrix")
    output = np.empty_like(values)
    offset = 0
    coarse_size = int(np.prod(sizes[0]))
    output[:coarse_size] = values[:coarse_size][::-1]
    offset = coarse_size
    for row in sizes[1:-1]:
        band_size = int(np.prod(row))
        for _ in range(3):
            output[offset : offset + band_size] = values[offset : offset + band_size][::-1]
            offset += band_size
    if offset != len(values):
        raise ValueError("bookkeeping sizes do not match the coefficient vector")
    return output


def cil_wave_ord_2d_image(coefficients: ArrayLike, n: int, nres: int) -> NDArray:
    """Arrange MATLAB-ordered wavelet coefficients as a nested coefficient image."""

    values = np.asarray(coefficients).reshape(-1)
    if len(values) != n * n:
        raise ValueError("coefficients must contain n**2 entries")
    coarse = n // (2**nres)
    image = np.zeros((n, n), dtype=values.dtype)
    offset = coarse**2
    image[:coarse, :coarse] = values[:offset].reshape((coarse, coarse), order="F")
    side = coarse
    for _ in range(nres):
        size = side**2
        horizontal, vertical, diagonal = (
            values[offset + k * size : offset + (k + 1) * size].reshape((side, side), order="F")
            for k in range(3)
        )
        image[side : 2 * side, :side] = horizontal
        image[:side, side : 2 * side] = vertical
        image[side : 2 * side, side : 2 * side] = diagonal
        offset += 3 * size
        side *= 2
    return image


def cil_wave_ord_2d_leveled(image: ArrayLike, nres: int) -> NDArray:
    """Invert :func:`cil_wave_ord_2d_image`."""

    values = np.asarray(image)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("image must be square")
    n = values.shape[0]
    coarse = n // (2**nres)
    flat = [values[:coarse, :coarse].reshape(-1, order="F")]
    side = coarse
    for _ in range(nres):
        flat.extend(
            band.reshape(-1, order="F")
            for band in (
                values[side : 2 * side, :side],
                values[:side, side : 2 * side],
                values[side : 2 * side, side : 2 * side],
            )
        )
        side *= 2
    return np.concatenate(flat)


def cil_wavelet_sparsify2d(
    image: ArrayLike,
    fraction: float,
    vm: int = 4,
    nres: int | None = None,
) -> tuple[NDArray, NDArray]:
    """Retain a fraction of the largest 2-D periodic wavelet coefficients."""

    values = np.asarray(image)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("image must be square")
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must lie in [0, 1]")
    n = values.shape[0]
    if nres is None:
        wavelet = _pywt().Wavelet(f"db{vm}")
        nres = max(1, _pywt().dwt_max_level(n, wavelet.dec_len))
    coefficients = wavelet_decompose2(values, nres, f"db{vm}")
    keep = int(round(fraction * coefficients.size))
    sparse = np.zeros_like(coefficients)
    if keep:
        selected = np.argpartition(np.abs(coefficients), -keep)[-keep:]
        sparse[selected] = coefficients[selected]
    return wavelet_reconstruct2(sparse, n, nres, f"db{vm}"), sparse
