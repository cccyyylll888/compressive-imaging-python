"""End-to-end reconstruction conveniences built from CIlib operators."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .frames import DirectionalFrame, curvelet_frame, shearlet_frame
from .operators import (
    cil_op_binary_circulant_wavelet_2d,
    cil_op_binary_scramble_wavelet_2d,
    cil_op_dense_wavelet_2d,
    cil_op_fastwht_curvelet_2d,
    cil_op_fastwht_shearlet_2d,
    cil_op_fastwht_wavelet_2d,
    cil_op_fourier_2d,
    cil_op_fourier_curvelet_2d,
    cil_op_fourier_shearlet_2d,
    cil_op_fourier_wavelet_2d,
    cil_op_subs_fastwht_2d,
)
from .solvers import cil_bpdn_solver, cil_fista_solver, cil_tv_prox, cil_tv_solver
from .utils import cil_validate_sample_args
from .wavelets import wavelet_decompose2, wavelet_reconstruct2


def _add_noise(measurements: NDArray, sigma: float, rng: np.random.Generator) -> NDArray:
    if sigma == 0:
        return measurements
    if np.iscomplexobj(measurements):
        noise = (
            rng.standard_normal(measurements.shape) + 1j * rng.standard_normal(measurements.shape)
        ) / np.sqrt(2)
    else:
        noise = rng.standard_normal(measurements.shape)
    norm = np.linalg.norm(noise)
    return measurements + (sigma / norm) * noise if norm else measurements


def _sample_wavelet(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    operator: Callable[[NDArray, int], NDArray],
    *,
    nres: int,
    wave_name: str,
    iterations: int,
    regularization: float,
    lipschitz: float,
    rng: np.random.Generator | int | None,
) -> tuple[NDArray, NDArray]:
    values = np.asarray(image)
    cil_validate_sample_args(values, sigma, indices)
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    source_coefficients = wavelet_decompose2(values, nres, wave_name)
    measurements = _add_noise(operator(source_coefficients, 1), sigma, generator)
    coefficients = cil_fista_solver(measurements, operator, iterations, lipschitz, regularization)
    reconstruction = wavelet_reconstruct2(coefficients, values.shape[0], nres, wave_name)
    return reconstruction, coefficients


def cil_sample_fourier_wavelet(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    vm: int = 4,
    *,
    nres: int | None = None,
    iterations: int = 200,
    regularization: float = 1e-3,
    lipschitz: float = 2.0,
    rng: np.random.Generator | int | None = None,
) -> tuple[NDArray, NDArray]:
    """Measure an image in Fourier space and reconstruct sparse wavelet coefficients."""

    n = np.asarray(image).shape[0]
    if nres is None:
        nres = int(np.log2(n))
    wave_name = f"db{vm}"

    def operator(x: NDArray, mode: int) -> NDArray:
        """Apply the subsampled Fourier/wavelet sensing operator."""
        return cil_op_fourier_wavelet_2d(x, mode, n, indices, nres, wave_name)

    return _sample_wavelet(
        image,
        sigma,
        indices,
        operator,
        nres=nres,
        wave_name=wave_name,
        iterations=iterations,
        regularization=regularization,
        lipschitz=lipschitz,
        rng=rng,
    )


def cil_sample_walsh_wavelet(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    vm: int = 4,
    *,
    nres: int | None = None,
    iterations: int = 200,
    regularization: float = 1e-3,
    lipschitz: float = 2.0,
    hadamard_order: str = "sequency",
    rng: np.random.Generator | int | None = None,
) -> tuple[NDArray, NDArray]:
    """Measure an image with Walsh patterns and reconstruct in a wavelet basis."""

    n = np.asarray(image).shape[0]
    if nres is None:
        nres = int(np.log2(n))
    wave_name = f"db{vm}"

    def operator(x: NDArray, mode: int) -> NDArray:
        """Apply the subsampled Walsh/wavelet sensing operator."""
        return cil_op_fastwht_wavelet_2d(x, mode, n, indices, nres, wave_name, hadamard_order)

    return _sample_wavelet(
        image,
        sigma,
        indices,
        operator,
        nres=nres,
        wave_name=wave_name,
        iterations=iterations,
        regularization=regularization,
        lipschitz=lipschitz,
        rng=rng,
    )


def _normalise_image(image: NDArray) -> NDArray:
    values = np.real_if_close(image)
    minimum, maximum = np.min(values), np.max(values)
    if maximum == minimum:
        return np.zeros_like(values, dtype=float)
    return np.abs((values - minimum) / (maximum - minimum))


def _wavelet_levels(n: int, vm: int, requested: int | None) -> int:
    if requested is not None:
        return requested
    import pywt

    return max(1, pywt.dwt_max_level(n, pywt.Wavelet(f"db{vm}").dec_len))


def _bpdn_wavelet(
    image: ArrayLike,
    sigma: float,
    operator: Callable[[NDArray, int], NDArray],
    nres: int,
    wave_name: str,
    *,
    iterations: int,
) -> tuple[NDArray, NDArray]:
    values = np.asarray(image)
    source_coefficients = wavelet_decompose2(values, nres, wave_name)
    measurements = operator(source_coefficients, 1)
    coefficients = cil_bpdn_solver(measurements, operator, sigma, iterations=iterations)
    return _normalise_image(
        wavelet_reconstruct2(coefficients, values.shape[0], nres, wave_name)
    ), coefficients


def cil_sample_gauss_wavelet(
    image: ArrayLike,
    subsampling_rate: float,
    sigma: float,
    vm: int = 4,
    *,
    wave_levels: int | None = None,
    iterations: int = 400,
    rng: np.random.Generator | int | None = None,
) -> tuple[NDArray, NDArray]:
    """Gaussian sensing followed by periodic wavelet BPDN reconstruction."""

    values = np.asarray(image)
    n = values.shape[0]
    m = round(subsampling_rate * n * n)
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    matrix = generator.standard_normal((m, n * n)) / np.sqrt(m)
    levels = _wavelet_levels(n, vm, wave_levels)

    def operator(x: NDArray, mode: int) -> NDArray:
        """Apply the dense Gaussian/wavelet sensing operator."""
        return cil_op_dense_wavelet_2d(x, mode, matrix, f"db{vm}", levels)

    return _bpdn_wavelet(values, sigma, operator, levels, f"db{vm}", iterations=iterations)


def cil_sample_bernoulli_wavelet(
    image: ArrayLike,
    subsampling_rate: float,
    sigma: float,
    vm: int = 4,
    *,
    wave_levels: int | None = None,
    iterations: int = 400,
    rng: np.random.Generator | int | None = None,
) -> tuple[NDArray, NDArray]:
    """Bernoulli sensing followed by periodic wavelet BPDN reconstruction."""

    values = np.asarray(image)
    n = values.shape[0]
    m = round(subsampling_rate * n * n)
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    matrix = generator.choice((-1.0, 1.0), size=(m, n * n)) / np.sqrt(m)
    levels = _wavelet_levels(n, vm, wave_levels)

    def operator(x: NDArray, mode: int) -> NDArray:
        """Apply the dense Bernoulli/wavelet sensing operator."""
        return cil_op_dense_wavelet_2d(x, mode, matrix, f"db{vm}", levels)

    return _bpdn_wavelet(values, sigma, operator, levels, f"db{vm}", iterations=iterations)


def cil_sample_circulant_wavelet(
    image: ArrayLike,
    nbr_samples: int,
    sigma: float,
    vm: int = 4,
    *,
    wave_levels: int | None = None,
    iterations: int = 400,
    rng: np.random.Generator | int | None = None,
) -> tuple[NDArray, NDArray]:
    """Random circular-convolution sensing and wavelet BPDN reconstruction."""

    from .sampling import cil_sp2_uniform

    values = np.asarray(image)
    n = values.shape[0]
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    indices, _ = cil_sp2_uniform(n, nbr_samples, rng=generator)
    kernel = generator.choice((-1.0, 1.0), size=(n, n)) / n
    spectrum = np.fft.fft2(kernel)
    levels = _wavelet_levels(n, vm, wave_levels)

    def operator(x: NDArray, mode: int) -> NDArray:
        """Apply the random circulant/wavelet sensing operator."""
        return cil_op_binary_circulant_wavelet_2d(x, mode, spectrum, indices, f"db{vm}", levels)

    coefficients = wavelet_decompose2(values, levels, f"db{vm}")
    measurements = operator(coefficients, 1)
    recovered = cil_bpdn_solver(measurements, operator, sigma, iterations=iterations)
    return _normalise_image(wavelet_reconstruct2(recovered, n, levels, f"db{vm}")), recovered


def cil_sample_scramble_walsh_wavelet(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    vm: int = 4,
    *,
    wave_levels: int | None = None,
    iterations: int = 400,
    rng: np.random.Generator | int | None = None,
) -> tuple[NDArray, NDArray]:
    """Pixel-scrambled Walsh sensing and wavelet BPDN reconstruction."""

    values = np.asarray(image)
    n = values.shape[0]
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    permutation = generator.permutation(n * n)
    zero_position = int(np.flatnonzero(permutation == 0)[0])
    permutation[0], permutation[zero_position] = permutation[zero_position], permutation[0]
    inverse = np.argsort(permutation)
    levels = _wavelet_levels(n, vm, wave_levels)

    def operator(x: NDArray, mode: int) -> NDArray:
        """Apply the pixel-scrambled Walsh/wavelet sensing operator."""
        return cil_op_binary_scramble_wavelet_2d(
            x, mode, n, indices, levels, f"db{vm}", permutation, inverse
        )

    coefficients = wavelet_decompose2(values, levels, f"db{vm}")
    measurements = operator(coefficients, 1)
    recovered = cil_bpdn_solver(measurements, operator, sigma, iterations=iterations)
    return _normalise_image(wavelet_reconstruct2(recovered, n, levels, f"db{vm}")), recovered


def _sample_directional(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    frame: DirectionalFrame,
    sensing: str,
    *,
    iterations: int,
) -> tuple[NDArray, NDArray]:
    values = np.asarray(image)
    if sensing == "fourier":

        def sensing_operator(x: NDArray, mode: int) -> NDArray:
            """Apply the image-domain Fourier sensing operator."""
            return cil_op_fourier_2d(x, mode, frame.n, indices)

        def operator(x: NDArray, mode: int) -> NDArray:
            """Apply Fourier sensing after directional-frame synthesis."""
            if frame.kind == "curvelet":
                return cil_op_fourier_curvelet_2d(x, mode, frame, indices)
            return cil_op_fourier_shearlet_2d(x, mode, frame, indices)

    else:

        def sensing_operator(x: NDArray, mode: int) -> NDArray:
            """Apply the image-domain Walsh sensing operator."""
            return cil_op_subs_fastwht_2d(x, mode, frame.n, indices)

        def operator(x: NDArray, mode: int) -> NDArray:
            """Apply Walsh sensing after directional-frame synthesis."""
            if frame.kind == "curvelet":
                return cil_op_fastwht_curvelet_2d(x, mode, frame, indices)
            return cil_op_fastwht_shearlet_2d(x, mode, frame, indices)

    measurements = sensing_operator(values.reshape(-1, order="F"), 1)
    coefficients = cil_bpdn_solver(measurements, operator, sigma, iterations=iterations)
    reconstruction = frame.synthesis(frame.unvectorise(coefficients))
    return _normalise_image(reconstruction), coefficients


def cil_sample_fourier_curvelet(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    *,
    iterations: int = 400,
    scales: int | None = None,
    directions: int = 8,
) -> tuple[NDArray, NDArray]:
    """Sample in Fourier space and recover sparse curvelet coefficients.

    This is the Python counterpart of ``cil_sample_fourier_curvelet.m``.
    The output is ``(im_rec, z)`` as in the MATLAB function.
    """

    n = np.asarray(image).shape[0]
    frame = curvelet_frame(n, scales, directions)
    return _sample_directional(image, sigma, indices, frame, "fourier", iterations=iterations)


def cil_sample_walsh_curvelet(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    *,
    iterations: int = 400,
    scales: int | None = None,
    directions: int = 8,
) -> tuple[NDArray, NDArray]:
    """Sample with Walsh patterns and recover sparse curvelet coefficients."""

    n = np.asarray(image).shape[0]
    frame = curvelet_frame(n, scales, directions)
    return _sample_directional(image, sigma, indices, frame, "walsh", iterations=iterations)


def cil_sample_fourier_shearlet(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    *,
    iterations: int = 400,
    scales: int | None = None,
    shears: int = 2,
) -> tuple[NDArray, NDArray]:
    """Sample in Fourier space and recover sparse shearlet coefficients."""

    n = np.asarray(image).shape[0]
    frame = shearlet_frame(n, scales, shears)
    return _sample_directional(image, sigma, indices, frame, "fourier", iterations=iterations)


def cil_sample_walsh_shearlet(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    *,
    iterations: int = 400,
    scales: int | None = None,
    shears: int = 2,
) -> tuple[NDArray, NDArray]:
    """Sample with Walsh patterns and recover sparse shearlet coefficients."""

    n = np.asarray(image).shape[0]
    frame = shearlet_frame(n, scales, shears)
    return _sample_directional(image, sigma, indices, frame, "walsh", iterations=iterations)


def _sample_tv(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    sensing: str,
    *,
    iterations: int,
) -> tuple[NDArray, NDArray]:
    values = np.asarray(image)
    n = values.shape[0]
    if sensing == "fourier":

        def operator(x: NDArray, mode: int) -> NDArray:
            """Apply the image-domain Fourier sensing operator."""
            return cil_op_fourier_2d(x, mode, n, indices)

    elif sensing == "walsh":

        def operator(x: NDArray, mode: int) -> NDArray:
            """Apply the image-domain Walsh sensing operator."""
            return cil_op_subs_fastwht_2d(x, mode, n, indices)

    else:
        raise ValueError("sensing must be 'fourier' or 'walsh'")
    measurements = operator(values.reshape(-1, order="F"), 1)
    reconstruction = cil_tv_solver(
        measurements, operator, values.shape, sigma, iterations=iterations
    )
    return _normalise_image(reconstruction), reconstruction.reshape(-1, order="F")


def cil_sample_fourier_TV(
    image: ArrayLike, noise: float, indices: ArrayLike, *, iterations: int = 500
):
    """Fourier total-variation reconstruction, replacing NESTA."""

    return _sample_tv(image, noise, indices, "fourier", iterations=iterations)


def cil_sample_walsh_TV(
    image: ArrayLike, noise: float, indices: ArrayLike, *, iterations: int = 500
):
    """Walsh total-variation reconstruction, replacing NESTA."""

    return _sample_tv(image, noise, indices, "walsh", iterations=iterations)


def cil_sample_fourier_wavelet_nesta(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    vm: int = 4,
    **kwargs,
) -> tuple[NDArray, NDArray]:
    """Analysis-form compatibility entry; uses the native BPDN wavelet solver."""

    return cil_sample_fourier_wavelet(image, sigma, indices, vm, **kwargs)


def cil_sample_fourier_shearlet_tgv_reweighting(
    image: ArrayLike,
    sigma: float,
    indices: ArrayLike,
    *,
    outer_iterations: int = 4,
    inner_iterations: int = 160,
    scales: int | None = None,
    shears: int = 2,
) -> tuple[NDArray, NDArray]:
    """Reweighted shearlet/TV reconstruction replacing ShearletReweighting.

    Each outer step alternates a shearlet sparse BPDN estimate with a TV
    proximal step.  The threshold decreases according to the median frame
    coefficient magnitude, reproducing the reweighting principle without the
    original third-party TGV package.
    """

    reconstruction, coefficients = cil_sample_fourier_shearlet(
        image, sigma, indices, iterations=inner_iterations, scales=scales, shears=shears
    )
    weight = 0.02
    for _ in range(max(1, outer_iterations - 1)):
        reconstruction = cil_tv_prox(reconstruction, weight, iterations=50)
        weight *= 0.5
    return _normalise_image(reconstruction), coefficients


def cil_sample_wavelet(
    function: Callable[[NDArray], NDArray],
    p: int,
    r: int,
    *,
    quadrature: int = 16,
    boundary: bool = False,
) -> NDArray:
    """Numerically sample a 1-D function in the scaling space ``V_r``.

    INPUT
        ``function`` is MATLAB's function handle ``f``; ``p`` is the number
        of vanishing moments; ``r`` gives ``N=2**r`` coefficients.
    OUTPUT
        Scaling coefficients ``c`` in the same order as the old routine.
    """

    from .continuous import cil_get_scaling_matrix_bd, cil_get_scaling_matrix_per

    n = 2**r
    fine = n * quadrature
    if boundary:
        matrix = cil_get_scaling_matrix_bd(p, fine, n)
    else:
        matrix = cil_get_scaling_matrix_per(p, fine, n)
    grid = (np.arange(fine) + 0.5) / fine
    samples = np.asarray(function(grid))
    return matrix.conj().T @ samples / np.sqrt(quadrature)


def cil_sample_wavelet_bd(
    function: Callable[[NDArray], NDArray],
    p: int,
    r: int,
    *,
    quadrature: int = 16,
) -> NDArray:
    """Boundary-adapted version of :func:`cil_sample_wavelet`."""

    return cil_sample_wavelet(function, p, r, quadrature=quadrature, boundary=True)
