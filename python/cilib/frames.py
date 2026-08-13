"""Native multiscale directional frames used in place of CurveLab/ShearLab.

The original MATLAB scripts delegate their curvelet and shearlet transforms to
third-party toolboxes.  This module provides self-contained Parseval frequency
frames with the same analysis/synthesis semantics.  They are not intended to
be coefficient-for-coefficient replicas of those proprietary toolbox builds,
but implement the same multiscale directional-sparsity algorithms in Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _frequency_grid(n: int) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    f = np.fft.fftfreq(n)
    fy, fx = np.meshgrid(f, f, indexing="ij")
    radius = np.sqrt(fx * fx + fy * fy)
    angle = np.arctan2(fy, fx)
    return fx, fy, radius, angle


def _normalise_filters(raw: list[NDArray]) -> NDArray:
    bank = np.asarray(raw, dtype=float)
    denominator = np.sqrt(np.sum(bank * bank, axis=0))
    denominator[denominator < np.finfo(float).eps] = 1
    return bank / denominator


def _angular_distance(angle: NDArray, centre: float, period: float = 2 * np.pi) -> NDArray:
    return np.abs((angle - centre + period / 2) % period - period / 2)


def _curvelet_filters(n: int, scales: int, directions: int) -> NDArray:
    _, _, radius, angle = _frequency_grid(n)
    nyquist = np.sqrt(0.5)
    first = max(1 / n, nyquist / (2 ** (scales + 1)))
    centres = np.geomspace(first * 2, nyquist, scales)
    raw: list[NDArray] = [np.exp(-((radius / max(first * 2.5, 1 / n)) ** 4))]
    log_radius = np.log2(np.maximum(radius, 1 / (4 * n)))
    for scale, centre in enumerate(centres):
        width = 0.9 if scales > 1 else 2.0
        radial = np.exp(-0.5 * ((log_radius - np.log2(centre)) / width) ** 2)
        count = max(4, int(round(directions * 2 ** (scale / 2))))
        for direction in range(count):
            theta = 2 * np.pi * direction / count
            distance = _angular_distance(angle, theta)
            angular = np.cos(np.minimum(distance * count / 2, np.pi / 2)) ** 2
            raw.append(radial * angular)
    return _normalise_filters(raw)


def _shearlet_filters(n: int, scales: int, shears: int) -> NDArray:
    fx, fy, radius, _ = _frequency_grid(n)
    nyquist = np.sqrt(0.5)
    first = max(1 / n, nyquist / (2 ** (scales + 1)))
    centres = np.geomspace(first * 2, nyquist, scales)
    raw: list[NDArray] = [np.exp(-((radius / max(first * 2.5, 1 / n)) ** 4))]
    log_radius = np.log2(np.maximum(radius, 1 / (4 * n)))
    for scale, centre in enumerate(centres):
        radial = np.exp(-0.5 * ((log_radius - np.log2(centre)) / 0.9) ** 2)
        count = max(1, int(round(shears * 2 ** (scale / 2))))
        slope_x = fy / np.maximum(np.abs(fx), 1 / (4 * n))
        slope_y = fx / np.maximum(np.abs(fy), 1 / (4 * n))
        cone_x = np.abs(fx) >= np.abs(fy)
        cone_y = ~cone_x
        for shear in range(-count, count + 1):
            centre_slope = shear / count
            window_x = np.exp(-0.5 * ((slope_x - centre_slope) * count / 0.85) ** 2) * cone_x
            window_y = np.exp(-0.5 * ((slope_y - centre_slope) * count / 0.85) ** 2) * cone_y
            raw.extend((radial * window_x, radial * window_y))
    return _normalise_filters(raw)


@dataclass(frozen=True)
class DirectionalFrame:
    """A finite, real-filter Parseval frame on square periodic images."""

    n: int
    filters: NDArray
    kind: Literal["curvelet", "shearlet"]

    @property
    def coefficient_shape(self) -> tuple[int, int, int]:
        """Shape ``(bands, N, N)`` of the frame coefficient tensor."""

        return tuple(self.filters.shape)  # type: ignore[return-value]

    @property
    def coefficient_size(self) -> int:
        """Number of entries in the flattened coefficient vector."""

        return int(np.prod(self.filters.shape))

    def analysis(self, image: ArrayLike) -> NDArray:
        """Apply the frame analysis map to an ``N x N`` image."""

        values = np.asarray(image)
        if values.shape != (self.n, self.n):
            raise ValueError(f"expected image shape {(self.n, self.n)}, got {values.shape}")
        spectrum = np.fft.fft2(values, norm="ortho")
        return np.fft.ifft2(self.filters * spectrum[None, :, :], axes=(-2, -1), norm="ortho")

    def synthesis(self, coefficients: ArrayLike) -> NDArray:
        """Apply the Parseval synthesis map to a coefficient tensor."""

        values = np.asarray(coefficients)
        if values.size != self.coefficient_size:
            raise ValueError(f"expected {self.coefficient_size} coefficients")
        values = values.reshape(self.coefficient_shape)
        spectra = np.fft.fft2(values, axes=(-2, -1), norm="ortho")
        return np.fft.ifft2(np.sum(self.filters * spectra, axis=0), norm="ortho")

    def vectorise(self, coefficients: ArrayLike) -> NDArray:
        """Flatten a coefficient tensor for a convex solver."""

        return np.asarray(coefficients).reshape(-1)

    def unvectorise(self, vector: ArrayLike) -> NDArray:
        """Restore a solver vector to ``(bands, N, N)`` form."""

        values = np.asarray(vector)
        if values.size != self.coefficient_size:
            raise ValueError(f"expected {self.coefficient_size} coefficients")
        return values.reshape(self.coefficient_shape)


def curvelet_frame(n: int, scales: int | None = None, directions: int = 8) -> DirectionalFrame:
    """Construct a curvelet-style polar wedge Parseval frame."""

    if n < 4:
        raise ValueError("n must be at least 4")
    if scales is None:
        scales = max(1, int(np.log2(n)) - 3)
    return DirectionalFrame(n, _curvelet_filters(n, scales, directions), "curvelet")


def shearlet_frame(n: int, scales: int | None = None, shears: int = 2) -> DirectionalFrame:
    """Construct a cone-adapted shearlet-style Parseval frame."""

    if n < 4:
        raise ValueError("n must be at least 4")
    if scales is None:
        scales = max(1, int(np.log2(n)) - 3)
    return DirectionalFrame(n, _shearlet_filters(n, scales, shears), "shearlet")


def cil_find_curvelet_size(
    n: int, scales: int | None = None, directions: int = 8
) -> tuple[int, tuple[int, int, int]]:
    """Return flattened size and bookkeeping shape for the native frame."""

    frame = curvelet_frame(n, scales, directions)
    return frame.coefficient_size, frame.coefficient_shape


def fdct_wrapping_create_vector(coefficients: ArrayLike) -> NDArray:
    """Flatten directional coefficients (CurveLab compatibility helper)."""

    return np.asarray(coefficients).reshape(-1)


def fdct_wrapping_vector2cell(vector: ArrayLike, sizes: tuple[int, ...] | ArrayLike) -> NDArray:
    """Restore a flattened coefficient tensor from its bookkeeping shape."""

    shape = tuple(int(v) for v in np.asarray(sizes).reshape(-1))
    values = np.asarray(vector)
    if values.size != int(np.prod(shape)):
        raise ValueError("vector length and requested coefficient shape disagree")
    return values.reshape(shape)
