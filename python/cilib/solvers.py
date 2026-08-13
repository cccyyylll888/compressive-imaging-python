"""First-order sparse reconstruction solvers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

Operator = Callable[[NDArray, int], NDArray]


def _soft_threshold(values: NDArray, threshold: ArrayLike) -> NDArray:
    return np.maximum(1 - np.asarray(threshold) / np.maximum(np.abs(values), np.finfo(float).tiny), 0) * values


def cil_fista_solver(
    measurements: ArrayLike,
    operator: Operator,
    nbr_of_itr: int,
    lipschitz: float,
    regularization: float,
    *,
    callback: Callable[[int, NDArray], None] | None = None,
) -> NDArray:
    """Solve ``lambda*||x||_1 + ||Ax-b||_2^2`` with FISTA.

    ``operator(x, 1)`` applies the forward map and ``operator(y, 0)`` its
    adjoint, matching the MATLAB CIlib convention.
    """

    if nbr_of_itr < 1:
        raise ValueError("nbr_of_itr must be positive")
    if lipschitz <= 0 or regularization < 0:
        raise ValueError("lipschitz must be positive and regularization nonnegative")
    b = operator(np.asarray(measurements), 0)
    x_previous = np.array(b, copy=True)
    y_previous = np.array(x_previous, copy=True)
    t_previous = 1.0
    for iteration in range(1, nbr_of_itr + 1):
        z = y_previous - (2.0 / lipschitz) * (operator(operator(y_previous, 1), 0) - b)
        x = _soft_threshold(z, regularization / lipschitz)
        t = (1 + np.sqrt(1 + 4 * t_previous**2)) / 2
        y = x + ((t_previous - 1) / t) * (x - x_previous)
        x_previous, y_previous, t_previous = x, y, t
        if callback is not None:
            callback(iteration, x)
    return x


def cil_fista_solver_weighted(
    measurements: ArrayLike,
    operator: Operator,
    weights: ArrayLike,
    nbr_of_itr: int,
    lipschitz: float,
    regularization: float,
    *,
    callback: Callable[[int, NDArray], None] | None = None,
) -> NDArray:
    """Weighted-l1 variant of :func:`cil_fista_solver`."""

    weight_array = np.asarray(weights)
    if np.any(weight_array <= 0):
        raise ValueError("weights must be strictly positive")
    if nbr_of_itr < 1:
        raise ValueError("nbr_of_itr must be positive")
    if lipschitz <= 0 or regularization < 0:
        raise ValueError("lipschitz must be positive and regularization nonnegative")
    b = operator(np.asarray(measurements), 0)
    if weight_array.shape != b.shape:
        raise ValueError("weights must have the same shape as the reconstructed vector")
    x_previous = np.array(b, copy=True)
    y_previous = np.array(x_previous, copy=True)
    t_previous = 1.0
    for iteration in range(1, nbr_of_itr + 1):
        z = y_previous - (2.0 / lipschitz) * (operator(operator(y_previous, 1), 0) - b)
        x = _soft_threshold(z, regularization / (lipschitz * weight_array))
        t = (1 + np.sqrt(1 + 4 * t_previous**2)) / 2
        y = x + ((t_previous - 1) / t) * (x - x_previous)
        x_previous, y_previous, t_previous = x, y, t
        if callback is not None:
            callback(iteration, x)
    return x


def _estimate_lipschitz(operator: Operator, prototype: NDArray, iterations: int = 24) -> float:
    """Estimate ``2*||A||²`` for CIlib's squared-residual convention."""

    rng = np.random.default_rng(0)
    x = rng.standard_normal(prototype.shape)
    if np.iscomplexobj(prototype):
        x = x + 1j * rng.standard_normal(prototype.shape)
    x = x / max(np.linalg.norm(x), np.finfo(float).tiny)
    value = 1.0
    for _ in range(iterations):
        y = operator(operator(x, 1), 0)
        value = float(np.linalg.norm(y))
        if value == 0:
            return 2.0
        x = y / value
    return max(2.0 * value, np.finfo(float).eps)


def cil_bpdn_solver(
    measurements: ArrayLike,
    operator: Operator,
    sigma: float,
    *,
    iterations: int = 400,
    lambda_iterations: int = 18,
    lipschitz: float | None = None,
    callback: Callable[[int, NDArray], None] | None = None,
) -> NDArray:
    """Solve basis-pursuit denoising ``min ||x||₁, ||Ax-b||₂ <= sigma``.

    The routine follows the Pareto-curve idea used by SPGL1: a monotone
    bisection chooses the LASSO multiplier, while each inner problem is solved
    with warm-started FISTA.  It is dependency-free and supports real or
    complex operators using the traditional ``operator(x, mode)`` interface.
    """

    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    b = np.asarray(measurements)
    adjoint_b = np.asarray(operator(b, 0))
    if lipschitz is None:
        lipschitz = _estimate_lipschitz(operator, adjoint_b)
    if np.linalg.norm(b) <= sigma:
        return np.zeros_like(adjoint_b)

    def solve_lasso(lam: float, initial: NDArray) -> NDArray:
        x = np.array(initial, copy=True)
        y = np.array(x, copy=True)
        t = 1.0
        for _ in range(max(8, iterations // max(lambda_iterations, 1))):
            gradient = 2 * operator(operator(y, 1) - b, 0)
            candidate = _soft_threshold(y - gradient / lipschitz, lam / lipschitz)
            t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
            y = candidate + ((t - 1) / t_next) * (candidate - x)
            x, t = candidate, t_next
        return x

    high = float(2 * np.max(np.abs(adjoint_b)))
    low = 0.0
    x = np.zeros_like(adjoint_b)
    best = x
    for outer in range(lambda_iterations):
        lam = (low + high) / 2
        x = solve_lasso(lam, x)
        residual = float(np.linalg.norm(operator(x, 1) - b))
        best = x
        if callback is not None:
            callback(outer + 1, x)
        if residual > sigma:
            high = lam
        else:
            low = lam
    return best


def _divergence(px: NDArray, py: NDArray) -> NDArray:
    out = np.zeros_like(px)
    out[:, 0] = px[:, 0]
    out[:, 1:-1] = px[:, 1:-1] - px[:, :-2]
    out[:, -1] = -px[:, -2]
    out[0, :] += py[0, :]
    out[1:-1, :] += py[1:-1, :] - py[:-2, :]
    out[-1, :] += -py[-2, :]
    return out


def _tv_prox_real(image: NDArray, weight: float, iterations: int) -> NDArray:
    if weight <= 0:
        return np.array(image, copy=True)
    px = np.zeros_like(image, dtype=float)
    py = np.zeros_like(image, dtype=float)
    step = 0.249
    for _ in range(iterations):
        div = _divergence(px, py)
        u = image + weight * div
        gx = np.zeros_like(u)
        gy = np.zeros_like(u)
        gx[:, :-1] = np.diff(u, axis=1)
        gy[:-1, :] = np.diff(u, axis=0)
        scale = 1 + (step / weight) * np.sqrt(gx * gx + gy * gy)
        px = (px + (step / weight) * gx) / scale
        py = (py + (step / weight) * gy) / scale
    return image + weight * _divergence(px, py)


def cil_tv_prox(image: ArrayLike, weight: float, *, iterations: int = 40) -> NDArray:
    """Proximal map of isotropic total variation with Neumann boundaries."""

    values = np.asarray(image)
    if values.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if np.iscomplexobj(values):
        return _tv_prox_real(values.real, weight, iterations) + 1j * _tv_prox_real(
            values.imag, weight, iterations
        )
    return _tv_prox_real(values.astype(float, copy=False), weight, iterations)


def cil_tv_solver(
    measurements: ArrayLike,
    operator: Operator,
    image_shape: tuple[int, int],
    sigma: float,
    *,
    iterations: int = 250,
    lambda_iterations: int = 14,
    prox_iterations: int = 35,
    lipschitz: float | None = None,
) -> NDArray:
    """TV reconstruction with a residual bound, replacing CIlib's NESTA call."""

    b = np.asarray(measurements)
    prototype = np.asarray(operator(b, 0)).reshape(image_shape, order="F")
    if lipschitz is None:
        vector_prototype = prototype.reshape(-1, order="F")
        lipschitz = _estimate_lipschitz(operator, vector_prototype)

    def solve(weight: float, initial: NDArray) -> NDArray:
        x = np.array(initial, copy=True)
        y = np.array(x, copy=True)
        t = 1.0
        for _ in range(max(10, iterations // max(lambda_iterations, 1))):
            yv = y.reshape(-1, order="F")
            gradient = 2 * operator(operator(yv, 1) - b, 0).reshape(image_shape, order="F")
            candidate = cil_tv_prox(y - gradient / lipschitz, weight / lipschitz, iterations=prox_iterations)
            t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
            y = candidate + ((t - 1) / t_next) * (candidate - x)
            x, t = candidate, t_next
        return x

    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    x = np.zeros(image_shape, dtype=prototype.dtype)
    high = max(float(np.max(np.abs(prototype))), 1.0)
    low = 0.0
    for _ in range(lambda_iterations):
        weight = (low + high) / 2
        candidate = solve(weight, x)
        residual = np.linalg.norm(operator(candidate.reshape(-1, order="F"), 1) - b)
        x = candidate
        if residual > sigma:
            high = weight
        else:
            low = weight
    return x
