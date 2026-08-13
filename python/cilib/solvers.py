"""First-order convex solvers corresponding to CIlib's MATLAB routines.

Operator convention
-------------------
``operator(x, 1)`` computes ``A*x`` and ``operator(y, 0)`` computes ``A'*y``.
This is the same ``mode`` convention used by the original MATLAB files.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

Operator = Callable[[NDArray, int], NDArray]
Callback = Callable[[int, NDArray], None]


def _soft_threshold(values: NDArray, threshold: ArrayLike) -> NDArray:
    """Complex-valued soft thresholding, applied entry by entry."""

    magnitude = np.maximum(np.abs(values), np.finfo(float).tiny)
    shrinkage = np.maximum(1 - np.asarray(threshold) / magnitude, 0)
    return shrinkage * values


def _fista(
    measurements: ArrayLike,
    operator: Operator,
    nbr_of_itr: int,
    lipschitz: float,
    regularization: float,
    *,
    weights: NDArray | None = None,
    callback: Callback | None = None,
) -> NDArray:
    """Shared loop for the standard and weighted FISTA functions."""

    if nbr_of_itr < 1:
        raise ValueError("nbr_of_itr must be positive")
    if lipschitz <= 0 or regularization < 0:
        raise ValueError("lipschitz must be positive and regularization nonnegative")

    # MATLAB notation: b = A'*measurements and grad = 2*A'*(A*y-b).
    b = operator(np.asarray(measurements), 0)
    if weights is not None and weights.shape != b.shape:
        raise ValueError("weights must have the same shape as the reconstructed vector")

    threshold = regularization / lipschitz
    if weights is not None:
        threshold = threshold / weights

    x_old = np.array(b, copy=True)
    y = np.array(x_old, copy=True)
    t_old = 1.0

    for iteration in range(1, nbr_of_itr + 1):
        gradient = 2 * (operator(operator(y, 1), 0) - b)
        x = _soft_threshold(y - gradient / lipschitz, threshold)

        # Nesterov acceleration, matching cil_FISTA_solver.m.
        t = (1 + np.sqrt(1 + 4 * t_old**2)) / 2
        y = x + ((t_old - 1) / t) * (x - x_old)
        x_old, t_old = x, t

        if callback is not None:
            callback(iteration, x)
    return x_old


def cil_fista_solver(
    measurements: ArrayLike,
    operator: Operator,
    nbr_of_itr: int,
    lipschitz: float,
    regularization: float,
    *,
    callback: Callback | None = None,
) -> NDArray:
    """Solve ``lambda*||x||_1 + ||A*x-b||_2^2`` with FISTA.

    INPUT
        ``measurements`` is ``b``.  ``operator`` applies ``A`` or ``A'``.
        The remaining values match the arguments of ``cil_FISTA_solver.m``.
    OUTPUT
        The sparse coefficient vector ``x``.
    """

    return _fista(
        measurements,
        operator,
        nbr_of_itr,
        lipschitz,
        regularization,
        callback=callback,
    )


def cil_fista_solver_weighted(
    measurements: ArrayLike,
    operator: Operator,
    weights: ArrayLike,
    nbr_of_itr: int,
    lipschitz: float,
    regularization: float,
    *,
    callback: Callback | None = None,
) -> NDArray:
    """Weighted-l1 version of :func:`cil_fista_solver`.

    ``weights`` contains one positive value per reconstructed coefficient.
    Inputs and output otherwise match :func:`cil_fista_solver`.
    """

    weight_array = np.asarray(weights)
    if np.any(weight_array <= 0):
        raise ValueError("weights must be strictly positive")
    return _fista(
        measurements,
        operator,
        nbr_of_itr,
        lipschitz,
        regularization,
        weights=weight_array,
        callback=callback,
    )


def _estimate_lipschitz(operator: Operator, prototype: NDArray, iterations: int = 24) -> float:
    """Estimate ``2*||A||_2^2`` by power iteration."""

    rng = np.random.default_rng(0)
    x = rng.standard_normal(prototype.shape)
    if np.iscomplexobj(prototype):
        x = x + 1j * rng.standard_normal(prototype.shape)
    x /= max(np.linalg.norm(x), np.finfo(float).tiny)

    value = 1.0
    for _ in range(iterations):
        y = operator(operator(x, 1), 0)
        value = float(np.linalg.norm(y))
        if value == 0:
            return 2.0
        x = y / value
    return max(2 * value, np.finfo(float).eps)


def cil_bpdn_solver(
    measurements: ArrayLike,
    operator: Operator,
    sigma: float,
    *,
    iterations: int = 400,
    lambda_iterations: int = 18,
    lipschitz: float | None = None,
    callback: Callback | None = None,
) -> NDArray:
    """Solve basis-pursuit denoising with a residual bound.

    MODEL
        ``min ||x||_1  subject to  ||A*x-b||_2 <= sigma``.
    INPUT / OUTPUT
        ``measurements`` is ``b``; ``operator`` uses the MATLAB ``mode``
        convention; the return value is the sparse coefficient vector ``x``.

    A Pareto bisection chooses the LASSO multiplier.  Warm-started FISTA solves
    each inner problem, replacing the SPGL1 call in the MATLAB scripts.
    """

    if sigma < 0:
        raise ValueError("sigma must be nonnegative")

    b = np.asarray(measurements)
    adjoint_b = np.asarray(operator(b, 0))
    lipschitz = lipschitz or _estimate_lipschitz(operator, adjoint_b)
    if np.linalg.norm(b) <= sigma:
        return np.zeros_like(adjoint_b)

    inner_iterations = max(8, iterations // max(lambda_iterations, 1))

    def solve_lasso(lam: float, initial: NDArray) -> NDArray:
        """Solve one LASSO subproblem for the current lambda."""
        x = np.array(initial, copy=True)
        y = np.array(x, copy=True)
        t = 1.0
        for _ in range(inner_iterations):
            gradient = 2 * operator(operator(y, 1) - b, 0)
            candidate = _soft_threshold(y - gradient / lipschitz, lam / lipschitz)
            t_next = (1 + np.sqrt(1 + 4 * t**2)) / 2
            y = candidate + ((t - 1) / t_next) * (candidate - x)
            x, t = candidate, t_next
        return x

    low = 0.0
    high = float(2 * np.max(np.abs(adjoint_b)))
    x = np.zeros_like(adjoint_b)
    for outer in range(1, lambda_iterations + 1):
        lam = (low + high) / 2
        x = solve_lasso(lam, x)
        residual = float(np.linalg.norm(operator(x, 1) - b))

        if callback is not None:
            callback(outer, x)
        if residual > sigma:
            high = lam
        else:
            low = lam
    return x


def _divergence(px: NDArray, py: NDArray) -> NDArray:
    """Negative adjoint of the forward finite-difference gradient."""

    output = np.zeros_like(px)
    output[:, 0] = px[:, 0]
    output[:, 1:-1] = px[:, 1:-1] - px[:, :-2]
    output[:, -1] = -px[:, -2]
    output[0, :] += py[0, :]
    output[1:-1, :] += py[1:-1, :] - py[:-2, :]
    output[-1, :] -= py[-2, :]
    return output


def _tv_prox_real(image: NDArray, weight: float, iterations: int) -> NDArray:
    """Chambolle projection for a real-valued image."""

    if weight <= 0:
        return np.array(image, copy=True)

    px = np.zeros_like(image, dtype=float)
    py = np.zeros_like(image, dtype=float)
    step = 0.249
    for _ in range(iterations):
        u = image + weight * _divergence(px, py)
        gx = np.zeros_like(u)
        gy = np.zeros_like(u)
        gx[:, :-1] = np.diff(u, axis=1)
        gy[:-1, :] = np.diff(u, axis=0)

        scale = 1 + (step / weight) * np.sqrt(gx**2 + gy**2)
        px = (px + (step / weight) * gx) / scale
        py = (py + (step / weight) * gy) / scale
    return image + weight * _divergence(px, py)


def cil_tv_prox(image: ArrayLike, weight: float, *, iterations: int = 40) -> NDArray:
    """Apply the isotropic-TV proximal map with Neumann boundaries.

    Complex images are processed by applying the real algorithm separately to
    their real and imaginary parts.
    """

    values = np.asarray(image)
    if values.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if np.iscomplexobj(values):
        real = _tv_prox_real(values.real, weight, iterations)
        imaginary = _tv_prox_real(values.imag, weight, iterations)
        return real + 1j * imaginary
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
    """Recover an image by constrained total-variation minimisation.

    MODEL
        ``min TV(x)  subject to  ||A*x-b||_2 <= sigma``.
    INPUT / OUTPUT
        ``measurements`` is ``b``; ``image_shape`` is MATLAB's ``[N,N]``;
        the output is the reconstructed two-dimensional image.
    """

    if sigma < 0:
        raise ValueError("sigma must be nonnegative")

    b = np.asarray(measurements)
    prototype = np.asarray(operator(b, 0)).reshape(image_shape, order="F")
    if lipschitz is None:
        vector = prototype.reshape(-1, order="F")
        lipschitz = _estimate_lipschitz(operator, vector)

    inner_iterations = max(10, iterations // max(lambda_iterations, 1))

    def solve(weight: float, initial: NDArray) -> NDArray:
        """Solve one TV-regularized least-squares subproblem."""
        x = np.array(initial, copy=True)
        y = np.array(x, copy=True)
        t = 1.0
        for _ in range(inner_iterations):
            y_vector = y.reshape(-1, order="F")
            residual = operator(y_vector, 1) - b
            gradient = 2 * operator(residual, 0).reshape(image_shape, order="F")
            candidate = cil_tv_prox(
                y - gradient / lipschitz,
                weight / lipschitz,
                iterations=prox_iterations,
            )
            t_next = (1 + np.sqrt(1 + 4 * t**2)) / 2
            y = candidate + ((t - 1) / t_next) * (candidate - x)
            x, t = candidate, t_next
        return x

    x = np.zeros(image_shape, dtype=prototype.dtype)
    low = 0.0
    high = max(float(np.max(np.abs(prototype))), 1.0)
    for _ in range(lambda_iterations):
        weight = (low + high) / 2
        x = solve(weight, x)
        x_vector = x.reshape(-1, order="F")
        residual = np.linalg.norm(operator(x_vector, 1) - b)
        if residual > sigma:
            high = weight
        else:
            low = weight
    return x
