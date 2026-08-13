"""Linear operators for compressive imaging."""

from __future__ import annotations

import functools

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._indexing import as_index_array, flatten_f, reshape_f
from .frames import DirectionalFrame
from .wavelets import wavelet_decompose2, wavelet_reconstruct2


def _is_forward(mode: int | str) -> bool:
    return mode == 1 or (isinstance(mode, str) and mode.lower() in {"notransp", "forward"})


def cil_op_fourier_2d(x: ArrayLike, mode: int | str, n: int, indices: ArrayLike) -> NDArray:
    """Apply a unitary centred 2-D Fourier projection or its adjoint."""

    idx = as_index_array(indices, n * n)
    values = np.asarray(x).reshape(-1)
    if _is_forward(mode):
        if len(values) != n * n:
            raise ValueError("forward input must contain n**2 entries")
        transformed = np.fft.fftshift(np.fft.fft2(reshape_f(values, (n, n)))) / n
        return flatten_f(transformed)[idx]
    if len(values) != len(idx):
        raise ValueError("adjoint input length must equal len(indices)")
    spectrum = np.zeros(n * n, dtype=np.result_type(values, complex))
    np.add.at(spectrum, idx, values)
    image = np.fft.ifft2(np.fft.ifftshift(reshape_f(spectrum, (n, n)))) * n
    return flatten_f(image)


def _fwht_axis(values: NDArray, axis: int) -> NDArray:
    moved = np.moveaxis(np.asarray(values), axis, -1).copy()
    n = moved.shape[-1]
    if n <= 0 or n & (n - 1):
        raise ValueError("Walsh-Hadamard dimensions must be powers of two")
    width = 1
    while width < n:
        blocks = moved.reshape(*moved.shape[:-1], -1, 2 * width)
        left = blocks[..., :width].copy()
        right = blocks[..., width : 2 * width].copy()
        blocks[..., :width] = left + right
        blocks[..., width : 2 * width] = left - right
        width *= 2
    return np.moveaxis(moved / np.sqrt(n), -1, axis)


@functools.lru_cache(maxsize=None)
def _walsh_permutation(n: int, order: str) -> NDArray[np.intp]:
    key = order.lower()
    if key in {"hadamard", "natural"}:
        return np.arange(n, dtype=np.intp)
    if key == "dyadic":
        values = np.arange(n, dtype=np.intp)
        return values ^ (values >> 1)
    if key != "sequency":
        raise ValueError("order must be 'sequency', 'hadamard', or 'dyadic'")
    # Sequency position k maps to the bit-reversed Gray-code Sylvester row.
    bits = int(np.log2(n))
    gray = np.arange(n, dtype=np.intp)
    gray ^= gray >> 1
    reversed_bits = np.zeros(n, dtype=np.intp)
    for bit in range(bits):
        reversed_bits |= ((gray >> bit) & 1) << (bits - bit - 1)
    return reversed_bits


def cil_op_fastwht_2d(x: ArrayLike, order: str = "sequency", *, adjoint: bool = False) -> NDArray:
    """Apply the unitary two-dimensional Walsh-Hadamard transform."""

    values = np.asarray(x)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("input must be square")
    permutation = _walsh_permutation(values.shape[0], order)
    if adjoint:
        inverse = np.argsort(permutation)
        reordered = values[np.ix_(inverse, inverse)]
        return _fwht_axis(_fwht_axis(reordered, 0), 1)
    transformed = _fwht_axis(_fwht_axis(values, 0), 1)
    return transformed[np.ix_(permutation, permutation)]


def cil_op_subs_fastwht_2d(
    x: ArrayLike, mode: int | str, n: int, indices: ArrayLike, order: str = "sequency"
) -> NDArray:
    """Apply a subsampled 2-D Walsh-Hadamard transform or its adjoint."""

    idx = as_index_array(indices, n * n)
    values = np.asarray(x).reshape(-1)
    if _is_forward(mode):
        if len(values) != n * n:
            raise ValueError("forward input must contain n**2 entries")
        return flatten_f(cil_op_fastwht_2d(reshape_f(values, (n, n)), order))[idx]
    if len(values) != len(idx):
        raise ValueError("adjoint input length must equal len(indices)")
    sampled = np.zeros(n * n, dtype=values.dtype)
    np.add.at(sampled, idx, values)
    transformed = cil_op_fastwht_2d(reshape_f(sampled, (n, n)), order, adjoint=True)
    return flatten_f(transformed)


def cil_op_binary_circulant_2d(
    x: ArrayLike, mode: int | str, spectrum: ArrayLike, indices: ArrayLike
) -> NDArray:
    """Apply a subsampled circular convolution or its adjoint."""

    diagonal = np.asarray(spectrum)
    if diagonal.ndim != 2 or diagonal.shape[0] != diagonal.shape[1]:
        raise ValueError("spectrum must be square")
    n = diagonal.shape[0]
    idx = as_index_array(indices, n * n)
    values = np.asarray(x).reshape(-1)
    if _is_forward(mode):
        if len(values) != n * n:
            raise ValueError("forward input must contain n**2 entries")
        convolved = np.fft.ifft2(diagonal * np.fft.fft2(reshape_f(values, (n, n))))
        return flatten_f(convolved)[idx]
    if len(values) != len(idx):
        raise ValueError("adjoint input length must equal len(indices)")
    sampled = np.zeros(n * n, dtype=np.result_type(values, complex))
    np.add.at(sampled, idx, values)
    convolved = np.fft.ifft2(np.conj(diagonal) * np.fft.fft2(reshape_f(sampled, (n, n))))
    return flatten_f(convolved)


def cil_op_binary_circulant_wavelet_2d(
    x: ArrayLike,
    mode: int | str,
    spectrum: ArrayLike,
    indices: ArrayLike,
    wave_name: str = "db4",
    nres: int | None = None,
) -> NDArray:
    """Compose inverse periodic DWT with subsampled circular convolution."""

    diagonal = np.asarray(spectrum)
    n = diagonal.shape[0]
    if nres is None:
        nres = int(np.log2(n))
    if _is_forward(mode):
        image = wavelet_reconstruct2(x, n, nres, wave_name)
        return cil_op_binary_circulant_2d(flatten_f(image), 1, diagonal, indices)
    image = reshape_f(cil_op_binary_circulant_2d(x, 0, diagonal, indices), (n, n))
    return wavelet_decompose2(image, nres, wave_name)


def cil_op_binary_scramble_wavelet_2d(
    x: ArrayLike,
    mode: int | str,
    n: int,
    indices: ArrayLike,
    nres: int,
    wave_name: str,
    permutation: ArrayLike,
    inverse_permutation: ArrayLike | None = None,
    hadamard_order: str = "sequency",
) -> NDArray:
    """Compose inverse DWT, a pixel permutation, and subsampled Walsh sensing."""

    perm = as_index_array(permutation, n * n)
    if len(perm) != n * n or len(np.unique(perm)) != n * n:
        raise ValueError("permutation must contain every integer in range(n**2)")
    inverse = (
        np.argsort(perm)
        if inverse_permutation is None
        else as_index_array(inverse_permutation, n * n)
    )
    if len(inverse) != n * n or not np.array_equal(inverse[perm], np.arange(n * n)):
        raise ValueError("inverse_permutation is not the inverse of permutation")
    if _is_forward(mode):
        pixels = flatten_f(wavelet_reconstruct2(x, n, nres, wave_name))[perm]
        return cil_op_subs_fastwht_2d(pixels, 1, n, indices, hadamard_order)
    pixels = cil_op_subs_fastwht_2d(x, 0, n, indices, hadamard_order)[inverse]
    return wavelet_decompose2(reshape_f(pixels, (n, n)), nres, wave_name)


def cil_op_fourier_wavelet_2d(
    x: ArrayLike, mode: int | str, n: int, indices: ArrayLike, nres: int, wave_name: str = "db4"
) -> NDArray:
    """Compose inverse periodic DWT with a subsampled centred Fourier map."""

    if _is_forward(mode):
        image = wavelet_reconstruct2(x, n, nres, wave_name)
        return cil_op_fourier_2d(flatten_f(image), 1, n, indices)
    image = reshape_f(cil_op_fourier_2d(x, 0, n, indices), (n, n))
    return wavelet_decompose2(image, nres, wave_name)


def cil_op_fastwht_wavelet_2d(
    x: ArrayLike,
    mode: int | str,
    n: int,
    indices: ArrayLike,
    nres: int,
    wave_name: str = "db4",
    hadamard_order: str = "sequency",
) -> NDArray:
    """Compose inverse periodic DWT with a subsampled Walsh-Hadamard map."""

    if _is_forward(mode):
        image = wavelet_reconstruct2(x, n, nres, wave_name)
        return cil_op_subs_fastwht_2d(flatten_f(image), 1, n, indices, hadamard_order)
    image = reshape_f(cil_op_subs_fastwht_2d(x, 0, n, indices, hadamard_order), (n, n))
    return wavelet_decompose2(image, nres, wave_name)


def cil_op_dense_wavelet_2d(
    x: ArrayLike,
    mode: int | str,
    matrix: ArrayLike,
    wave_name: str = "db4",
    nres: int | None = None,
) -> NDArray:
    """Compose a dense/sparse matrix with an inverse periodic DWT."""

    operator = matrix
    n_squared = int(operator.shape[1])
    n = int(round(np.sqrt(n_squared)))
    if n * n != n_squared:
        raise ValueError("matrix column count must be a square")
    if nres is None:
        nres = int(np.log2(n))
    if _is_forward(mode):
        return np.asarray(
            operator @ flatten_f(wavelet_reconstruct2(x, n, nres, wave_name))
        ).reshape(-1)
    image = reshape_f(operator.conjugate().T @ np.asarray(x).reshape(-1), (n, n))
    return wavelet_decompose2(image, nres, wave_name)


def cil_op_cont_radon_2d(
    x: ArrayLike,
    mode: int | str,
    matrix: ArrayLike,
    radial_indices: ArrayLike,
    sinogram_shape: tuple[int, int],
) -> NDArray:
    """Apply a matrix Radon operator while selecting radial bins in every view."""

    rows = as_index_array(radial_indices, sinogram_shape[0])
    values = np.asarray(x).reshape(-1)
    if _is_forward(mode):
        sinogram = np.asarray(matrix @ values).reshape(sinogram_shape, order="F")
        return sinogram[rows, :].reshape(-1, order="F")
    if len(values) != len(rows) * sinogram_shape[1]:
        raise ValueError("adjoint input has the wrong length")
    sinogram = np.zeros(sinogram_shape, dtype=values.dtype)
    sinogram[rows, :] = values.reshape((len(rows), sinogram_shape[1]), order="F")
    return np.asarray(matrix.conjugate().T @ flatten_f(sinogram)).reshape(-1)


def cil_op_cont_radon_wavelet_2d(
    x: ArrayLike,
    mode: int | str,
    matrix: ArrayLike,
    radial_indices: ArrayLike,
    sinogram_shape: tuple[int, int],
    wave_name: str = "db4",
    nres: int | None = None,
) -> NDArray:
    """Compose periodic inverse DWT, a matrix Radon map, and radial cropping."""

    n = int(round(np.sqrt(matrix.shape[1])))
    if nres is None:
        nres = int(np.log2(n))
    if _is_forward(mode):
        image = wavelet_reconstruct2(x, n, nres, wave_name)
        return cil_op_cont_radon_2d(flatten_f(image), 1, matrix, radial_indices, sinogram_shape)
    image = reshape_f(cil_op_cont_radon_2d(x, 0, matrix, radial_indices, sinogram_shape), (n, n))
    return wavelet_decompose2(image, nres, wave_name)


def _directional_operator(
    x: ArrayLike,
    mode: int | str,
    frame: DirectionalFrame,
    indices: ArrayLike,
    sensing: str,
    hadamard_order: str = "sequency",
) -> NDArray:
    if _is_forward(mode):
        image = frame.synthesis(frame.unvectorise(x))
        pixels = flatten_f(image)
        if sensing == "fourier":
            return cil_op_fourier_2d(pixels, 1, frame.n, indices)
        return cil_op_subs_fastwht_2d(pixels, 1, frame.n, indices, hadamard_order)
    if sensing == "fourier":
        pixels = cil_op_fourier_2d(x, 0, frame.n, indices)
    else:
        pixels = cil_op_subs_fastwht_2d(x, 0, frame.n, indices, hadamard_order)
    return frame.vectorise(frame.analysis(reshape_f(pixels, (frame.n, frame.n))))


def cil_op_fourier_curvelet_2d(
    x: ArrayLike, mode: int | str, frame: DirectionalFrame, indices: ArrayLike
) -> NDArray:
    """Compose the native curvelet frame with subsampled Fourier sensing."""

    if frame.kind != "curvelet":
        raise ValueError("frame must be a curvelet frame")
    return _directional_operator(x, mode, frame, indices, "fourier")


def cil_op_fastwht_curvelet_2d(
    x: ArrayLike,
    mode: int | str,
    frame: DirectionalFrame,
    indices: ArrayLike,
    hadamard_order: str = "sequency",
) -> NDArray:
    """Compose the native curvelet frame with subsampled Walsh sensing."""

    if frame.kind != "curvelet":
        raise ValueError("frame must be a curvelet frame")
    return _directional_operator(x, mode, frame, indices, "walsh", hadamard_order)


def cil_op_fourier_shearlet_2d(
    x: ArrayLike, mode: int | str, frame: DirectionalFrame, indices: ArrayLike
) -> NDArray:
    """Compose the native shearlet frame with subsampled Fourier sensing."""

    if frame.kind != "shearlet":
        raise ValueError("frame must be a shearlet frame")
    return _directional_operator(x, mode, frame, indices, "fourier")


def cil_op_fastwht_shearlet_2d(
    x: ArrayLike,
    mode: int | str,
    frame: DirectionalFrame,
    indices: ArrayLike,
    hadamard_order: str = "sequency",
) -> NDArray:
    """Compose the native shearlet frame with subsampled Walsh sensing."""

    if frame.kind != "shearlet":
        raise ValueError("frame must be a shearlet frame")
    return _directional_operator(x, mode, frame, indices, "walsh", hadamard_order)
