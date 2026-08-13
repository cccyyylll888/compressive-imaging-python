"""Image-domain helpers and analytic phantom projections."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def cil_discrete_radon(image: ArrayLike, theta: ArrayLike, *, circle: bool = False) -> NDArray:
    """Parallel-beam discrete Radon transform using bilinear rotation."""

    from scipy.ndimage import rotate

    values = np.asarray(image, dtype=float)
    if values.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if not circle:
        diagonal = int(np.ceil(np.sqrt(2) * max(values.shape)))
        padding = [
            (max(0, diagonal - side) // 2, max(0, diagonal - side + 1) // 2)
            for side in values.shape
        ]
        values = np.pad(values, padding)
    angles = np.asarray(theta, dtype=float).reshape(-1)
    return np.stack(
        [
            rotate(values, angle, reshape=False, order=1, mode="constant", prefilter=False).sum(
                axis=0
            )
            for angle in angles
        ],
        axis=1,
    )


def cil_inverse_radon(sinogram: ArrayLike, theta: ArrayLike, output_size: int) -> NDArray:
    """Filtered backprojection inverse of :func:`cil_discrete_radon`."""

    from scipy.ndimage import rotate

    values = np.asarray(sinogram, dtype=float)
    angles = np.asarray(theta, dtype=float).reshape(-1)
    if values.ndim != 2 or values.shape[1] != len(angles):
        raise ValueError("sinogram columns must correspond to theta")
    detector_count = values.shape[0]
    frequencies = np.fft.fftfreq(detector_count)
    ramp = 2 * np.abs(frequencies)
    filtered = np.fft.ifft(np.fft.fft(values, axis=0) * ramp[:, None], axis=0).real
    reconstruction = np.zeros((detector_count, detector_count), dtype=float)
    for column, angle in zip(filtered.T, angles, strict=True):
        sheet = np.tile(column, (detector_count, 1))
        reconstruction += rotate(
            sheet, -angle, reshape=False, order=1, mode="constant", prefilter=False
        )
    reconstruction *= np.pi / (2 * max(len(angles), 1))
    start = (detector_count - output_size) // 2
    return reconstruction[start : start + output_size, start : start + output_size]


def cil_rgb_complex_image(image: ArrayLike) -> NDArray[np.uint8]:
    """Encode complex phase as colour and magnitude as brightness."""

    values = np.asarray(image)
    phase = np.angle(values)
    amplitude = np.abs(values)
    maximum = np.max(amplitude, initial=0)
    if maximum:
        amplitude = amplitude / maximum
    rgb = np.empty((*values.shape, 3), dtype=float)
    rgb[..., 0] = 0.5 * (np.sin(phase) + 1) * amplitude
    rgb[..., 1] = 0.5 * (np.sin(phase + np.pi / 2) + 1) * amplitude
    rgb[..., 2] = 0.5 * (-np.sin(phase) + 1) * amplitude
    return np.asarray(np.clip(255 * rgb, 0, 255), dtype=np.uint8)


def cil_cont_radon_transform_ellipses(
    t: ArrayLike, theta: ArrayLike, ellipses: ArrayLike
) -> NDArray[np.float64]:
    """Compute the continuous Radon transform of constant-intensity ellipses."""

    radial = np.asarray(t, dtype=float).reshape(-1) * np.sqrt(2)
    angles = np.deg2rad(np.asarray(theta, dtype=float).reshape(-1))
    parameters = np.asarray(ellipses, dtype=float)
    if parameters.ndim == 1:
        parameters = parameters.reshape(1, -1)
    if parameters.ndim != 2 or parameters.shape[1] != 6:
        raise ValueError("ellipses must have shape (n, 6)")
    result = np.zeros((len(radial), len(angles)), dtype=float)
    for intensity, a, b, x0, y0, phi_degrees in parameters:
        phi = np.deg2rad(phi_degrees)
        for column, angle in enumerate(angles):
            shifted = radial - x0 * np.cos(angle) - y0 * np.sin(angle)
            relative = angle - phi
            boundary = a * a * np.cos(relative) ** 2 + b * b * np.sin(relative) ** 2
            inside = np.maximum(boundary - shifted**2, 0)
            result[:, column] += (
                (2 * intensity * a * b / boundary) * np.sqrt(inside) * (shifted**2 <= boundary)
            )
    return result


def cil_visualize_DAS_fourier_density(n: int, density: ArrayLike) -> NDArray[np.float64]:
    """Expand a multilevel Fourier density matrix into an ``n x n`` log image."""

    values = np.asarray(density, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or np.any(values <= 0):
        raise ValueError("density must be a square matrix with positive entries")
    levels = values.shape[0]
    j0 = int(round(np.log2(n))) - levels
    frequencies = np.arange(-n // 2, n // 2)
    labels = np.empty(n, dtype=int)
    labels.fill(-1)
    for level in range(levels):
        if level == 0:
            mask = (frequencies >= -(2**j0)) & (frequencies < 2**j0)
        else:
            lower, upper = 2 ** (j0 + level - 1), 2 ** (j0 + level)
            mask = ((frequencies >= -upper) & (frequencies < -lower)) | (
                (frequencies >= lower) & (frequencies < upper)
            )
        labels[mask] = level
    if np.any(labels < 0):
        raise ValueError("density level count is incompatible with n")
    return np.log(values)[np.ix_(labels, labels)]
