"""Continuous Fourier / wavelet sampling through oversampled scaling functions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._indexing import flatten_f
from .wavelets import wavelet_decompose2, wavelet_reconstruct2


def _validate_scaling_sizes(n: int, m: int) -> int:
    if n < 2 * m:
        raise ValueError("n must satisfy n >= 2*m")
    ratio = n / m
    level = int(round(np.log2(ratio)))
    if 2**level != ratio:
        raise ValueError("n/m must be a power of two")
    return level


def cil_get_scaling_matrix_per(vm: int, n: int, m: int) -> NDArray:
    """Sample the ``m`` periodic Daubechies scaling functions on ``n`` points."""

    import pywt

    level = _validate_scaling_sizes(n, m)
    wavelet = pywt.Wavelet(f"db{vm}")
    template = pywt.wavedec(np.zeros(n), wavelet, mode="periodization", level=level)
    if template[0].size != m:
        raise RuntimeError("unexpected PyWavelets approximation size")
    matrix = np.empty((n, m), dtype=float)
    for column in range(m):
        coefficients = [np.zeros_like(part) for part in template]
        coefficients[0][column] = 1
        matrix[:, column] = pywt.waverec(coefficients, wavelet, mode="periodization")[:n]
    return matrix


def cil_get_scaling_matrix_bd(vm: int, n: int, m: int) -> NDArray:
    """Sample boundary-adapted Daubechies scaling functions on ``n`` points.

    PyWavelets' symmetric extension replaces the MATLAB-only CDJV helper.  QR
    orthogonalisation preserves a numerically stable scaling space at the two
    boundaries while retaining the interior translates.
    """

    import pywt

    _validate_scaling_sizes(n, m)
    wavelet = pywt.Wavelet(f"db{vm}")
    phi, _, grid = wavelet.wavefun(level=max(5, int(np.log2(n / m)) + 3))
    support = max(float(grid[-1]), np.finfo(float).eps)
    points = (np.arange(n) + 0.5) * m / n
    matrix = np.zeros((n, m), dtype=float)
    for column in range(m):
        argument = points - column
        matrix[:, column] = np.interp(argument, grid / support, phi, left=0, right=0)
    # Reflect missing boundary mass and return an orthonormal basis for the span.
    matrix[:, 0] += matrix[::-1, 0]
    matrix[:, -1] += matrix[::-1, -1]
    q, _ = np.linalg.qr(matrix)
    return q[:, :m]


@dataclass(frozen=True)
class ContinuousFourierWaveletData:
    """Precomputed data for an oversampled continuous Fourier/wavelet map."""

    n: int
    m: int
    indices: NDArray
    vm: int
    levels: int
    wave_name: str
    scaling_matrix: NDArray
    boundary: bool = False


def cil_get_cont_fourier_wavelet_data(
    n: int,
    m: int,
    indices: ArrayLike,
    vm: int,
    *,
    boundary: bool | None = None,
    levels: int | None = None,
) -> ContinuousFourierWaveletData:
    """Prepare the continuous Fourier-wavelet operator used in Chapters 9/14."""

    if boundary is None:
        boundary = vm != 1
    index_array = np.asarray(indices, dtype=int).reshape(-1)
    if np.any((index_array < 0) | (index_array >= n * n)):
        raise ValueError("indices fall outside the Fourier grid")
    if levels is None:
        levels = int(np.log2(m))
    scaling = (
        cil_get_scaling_matrix_bd(vm, n, m) if boundary else cil_get_scaling_matrix_per(vm, n, m)
    )
    return ContinuousFourierWaveletData(n, m, index_array, vm, levels, f"db{vm}", scaling, boundary)


def cil_op_cont_fourier_wavelet_2d(
    values: ArrayLike,
    mode: int,
    data: ContinuousFourierWaveletData,
) -> NDArray:
    """Apply the oversampled continuous Fourier/wavelet map or its adjoint."""

    scaling = data.scaling_matrix
    if mode == 1:
        coefficients = np.asarray(values).reshape(-1)
        image = wavelet_reconstruct2(coefficients, data.m, data.levels, data.wave_name)
        sampled_function = scaling @ image @ scaling.T
        spectrum = np.fft.fft2(sampled_function, norm="ortho")
        return flatten_f(spectrum)[data.indices]
    if mode == 0:
        measurements = np.asarray(values).reshape(-1)
        if measurements.size != data.indices.size:
            raise ValueError("measurement length does not match sampling indices")
        spectrum = np.zeros(data.n * data.n, dtype=np.result_type(measurements, complex))
        np.add.at(spectrum, data.indices, measurements)
        sampled_function = np.fft.ifft2(spectrum.reshape((data.n, data.n), order="F"), norm="ortho")
        image = scaling.conj().T @ sampled_function @ scaling.conj()
        return wavelet_decompose2(image, data.levels, data.wave_name)
    raise ValueError("mode must be 1 (forward) or 0 (adjoint)")
