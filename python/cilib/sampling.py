"""Sampling-pattern generators ported from ``src/samp_patt``.

All returned indices are zero based and use MATLAB/Fortran linear ordering.
Functions accepting an ``rng`` parameter support a NumPy generator, an integer
seed, or ``None``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._indexing import flatten_f

ShapeFunction = Callable[[NDArray, NDArray, float], NDArray]
RngLike = np.random.Generator | int | None


def _rng(value: RngLike) -> np.random.Generator:
    return value if isinstance(value, np.random.Generator) else np.random.default_rng(value)


def _validate_sample_count(n: int, count: int) -> None:
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= count <= n * n:
        raise ValueError("nbr_samples must lie between 0 and n**2")


def _sample_candidates(
    candidates: ArrayLike, count: int, generator: np.random.Generator
) -> NDArray[np.intp]:
    values = np.asarray(candidates, dtype=np.intp).reshape(-1)
    if not 0 <= count <= len(values):
        raise ValueError(f"cannot draw {count} distinct samples from {len(values)} candidates")
    if count == 0:
        return np.empty(0, dtype=np.intp)
    return np.asarray(generator.choice(values, count, replace=False), dtype=np.intp)


def _weighted_choice(
    probabilities: ArrayLike, count: int, generator: np.random.Generator
) -> NDArray[np.intp]:
    weights = np.asarray(probabilities, dtype=float).reshape(-1)
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    if count > np.count_nonzero(weights):
        raise ValueError("not enough positive-probability entries for sampling without replacement")
    total = weights.sum()
    if total <= 0 and count:
        raise ValueError("at least one probability must be positive")
    return np.asarray(
        generator.choice(len(weights), count, replace=False, p=weights / total), dtype=np.intp
    )


def cil_map_norm(x: ArrayLike, y: ArrayLike, p: float) -> NDArray[np.float64]:
    """Vectorised p-norm of two-dimensional coordinates."""

    x_values, y_values = np.broadcast_arrays(np.asarray(x), np.asarray(y))
    absolute_x, absolute_y = np.abs(x_values), np.abs(y_values)
    if p == np.inf:
        return np.maximum(absolute_x, absolute_y)
    if p == -np.inf:
        return np.minimum(absolute_x, absolute_y)
    if p <= 0:
        raise ValueError("p must be positive or +/- infinity")
    return (absolute_x**p + absolute_y**p) ** (1 / p)


def cil_shape_ball(center: tuple[float, float], radius: float, p_norm: float = 2) -> ShapeFunction:
    """Return a scalable ball predicate using CIlib's 1-based coordinate grid."""

    if radius < 0:
        raise ValueError("radius must be nonnegative")

    def ball(x: NDArray, y: NDArray, scale: float) -> NDArray:
        """Return the indicator of the scaled p-norm ball."""
        return cil_map_norm(x - center[0], y - center[1], p_norm) <= radius * scale

    return ball


def cil_shape_ring(
    center: tuple[float, float], inner_radius: float, outer_radius: float, p_norm: float = 2
) -> ShapeFunction:
    """Return a scalable ring predicate."""

    if not 0 <= inner_radius <= outer_radius:
        raise ValueError("radii must satisfy 0 <= inner_radius <= outer_radius")
    inner = cil_shape_ball(center, inner_radius, p_norm)
    outer = cil_shape_ball(center, outer_radius, p_norm)
    return lambda x, y, scale: outer(x, y, scale) & ~inner(x, y, scale)


def cil_shape(shape_function: ShapeFunction, n: int, scale: float) -> NDArray[np.bool_]:
    """Rasterise a CIlib shape on the coordinate grid ``{1,...,n}^2``."""

    if n <= 0:
        raise ValueError("n must be positive")
    x, y = np.meshgrid(np.arange(1, n + 1), np.arange(1, n + 1), indexing="ij")
    mask = np.asarray(shape_function(x, y, scale), dtype=bool)
    if mask.shape != (n, n):
        raise ValueError("shape function must return an (n, n) boolean array")
    return mask


def cil_compute_bin_sizes(
    n: int, shape_function: ShapeFunction, scales: ArrayLike
) -> NDArray[np.int64]:
    """Count entries in each nested shape level and the exterior level."""

    scale_values = np.asarray(scales).reshape(-1)
    bins = np.zeros(len(scale_values) + 1, dtype=np.int64)
    previous = np.zeros((n, n), dtype=bool)
    for level, scale in enumerate(scale_values):
        current = cil_shape(shape_function, n, float(scale))
        if np.any(previous & ~current):
            raise ValueError("shape levels must be nested as scale increases")
        bins[level] = np.count_nonzero(current & ~previous)
        previous = current
    bins[-1] = np.count_nonzero(~previous)
    return bins


def cil_sp_from_shape(
    n: int,
    shape_function: ShapeFunction,
    scales: ArrayLike,
    levels: ArrayLike,
    *,
    rng: RngLike = None,
) -> NDArray[np.intp]:
    """Draw a requested number of samples from each nested shape level."""

    counts = np.asarray(levels, dtype=np.int64).reshape(-1)
    scale_values = np.asarray(scales).reshape(-1)
    if len(counts) != len(scale_values) + 1:
        raise ValueError("levels must have exactly len(scales)+1 entries")
    if np.any(counts < 0):
        raise ValueError("level sample counts must be nonnegative")
    generator = _rng(rng)
    previous = np.zeros((n, n), dtype=bool)
    samples: list[NDArray[np.intp]] = []
    for scale, count in zip(scale_values, counts[:-1], strict=True):
        current = cil_shape(shape_function, n, float(scale))
        if np.any(previous & ~current):
            raise ValueError("shape levels must be nested")
        candidates = np.flatnonzero(flatten_f(current & ~previous))
        samples.append(_sample_candidates(candidates, int(count), generator))
        previous = current
    samples.append(
        _sample_candidates(np.flatnonzero(flatten_f(~previous)), int(counts[-1]), generator)
    )
    return np.concatenate(samples) if samples else np.empty(0, dtype=np.intp)


def cil_compute_nbr_samples_in_each_level(
    nbr_samples: int, density: ArrayLike, vertical_bounds: ArrayLike, horizontal_bounds: ArrayLike
) -> NDArray[np.int64]:
    """Allocate an exact total sample count to capacity-constrained levels."""

    probabilities = np.asarray(density, dtype=float)
    bv = np.asarray(vertical_bounds, dtype=np.int64).reshape(-1)
    bh = np.asarray(horizontal_bounds, dtype=np.int64).reshape(-1)
    if probabilities.shape != (len(bv), len(bh)):
        raise ValueError("density shape must match the number of vertical and horizontal levels")
    if np.any(probabilities < 0) or not np.all(np.isfinite(probabilities)):
        raise ValueError("density must be finite and nonnegative")
    if np.any(np.diff(bv) <= 0) or np.any(np.diff(bh) <= 0) or np.any(bv <= 0) or np.any(bh <= 0):
        raise ValueError("bounds must be strictly increasing positive integers")
    heights = np.diff(np.concatenate(([0], bv)))
    widths = np.diff(np.concatenate(([0], bh)))
    capacity = np.outer(heights, widths)
    if not 0 <= nbr_samples <= int(capacity.sum()):
        raise ValueError("nbr_samples exceeds total level capacity")
    if nbr_samples == 0:
        return np.zeros_like(capacity)
    if probabilities.sum() == 0:
        raise ValueError("density must contain a positive value")
    probabilities = probabilities / probabilities.sum()

    def total(scale: float) -> int:
        """Count rounded samples after scaling and capacity clipping."""
        return int(np.minimum(np.floor(scale * probabilities + 0.5), capacity).sum())

    lower, upper = 0.0, float(nbr_samples)
    while total(upper) < nbr_samples:
        upper *= 2
    for _ in range(100):
        midpoint = (lower + upper) / 2
        if total(midpoint) < nbr_samples:
            lower = midpoint
        else:
            upper = midpoint
    raw = upper * probabilities
    allocation = np.minimum(np.floor(raw + 0.5), capacity).astype(np.int64)
    difference = nbr_samples - int(allocation.sum())
    if difference < 0:
        candidates = np.flatnonzero(allocation.ravel() > 0)
        priority = (allocation.ravel() - raw.ravel())[candidates]
        order = candidates[np.argsort(-priority, kind="stable")]
        allocation.ravel()[order[:-difference]] -= 1
    elif difference > 0:
        candidates = np.flatnonzero(allocation.ravel() < capacity.ravel())
        priority = (raw.ravel() - allocation.ravel())[candidates]
        order = candidates[np.argsort(-priority, kind="stable")]
        if difference > len(order):
            # This path is rare (large plateaus); fill available cells cyclically.
            for index in order:
                take = min(difference, int(capacity.ravel()[index] - allocation.ravel()[index]))
                allocation.ravel()[index] += take
                difference -= take
                if difference == 0:
                    break
        else:
            allocation.ravel()[order[:difference]] += 1
    if int(allocation.sum()) != nbr_samples:
        raise RuntimeError("internal allocation error")
    return allocation


def cil_sp2_uniform(
    n: int, nbr_samples: int, *, rng: RngLike = None
) -> tuple[NDArray[np.intp], str]:
    """Sample pixels uniformly without replacement."""

    _validate_sample_count(n, nbr_samples)
    indices = _sample_candidates(np.arange(n * n), nbr_samples, _rng(rng))
    return indices, "uniform"


def cil_sp2_power_law(
    n: int,
    nbr_samples: int,
    alpha: float,
    center: tuple[float, float],
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Sample without replacement with radial power-law probabilities."""

    _validate_sample_count(n, nbr_samples)
    x, y = np.meshgrid(np.arange(1, n + 1), np.arange(1, n + 1), indexing="ij")
    probability = 1 / (1 + (x - center[0]) ** 2 + (y - center[1]) ** 2) ** alpha
    indices = np.sort(_weighted_choice(flatten_f(probability), nbr_samples, _rng(rng)))
    return indices, "power_law_2d"


def cil_sp2_exp(
    n: int,
    nbr_samples: int,
    shape_function: ShapeFunction,
    a: float,
    r0: int,
    nbr_levels: int,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Generate the original exponential multilevel sampling pattern."""

    _validate_sample_count(n, nbr_samples)
    if a <= 0 or not 0 <= r0 < nbr_levels:
        raise ValueError("a must be positive and 0 <= r0 < nbr_levels")
    scales = np.rint(np.arange(1, nbr_levels + 1) * n / nbr_levels).astype(int)
    bins = cil_compute_bin_sizes(n, shape_function, scales)
    level_index = np.zeros(nbr_levels + 1)
    level_index[r0:] = np.arange(nbr_levels - r0 + 1)

    def count_for(b: float) -> NDArray[np.int64]:
        """Return sample counts generated by exponential rate ``b``."""
        density = np.exp(-((b * level_index / (nbr_levels - r0)) ** a))
        raw = density * bins
        counts = np.minimum(np.floor(raw + 0.5), bins).astype(np.int64)
        return counts

    if nbr_samples < int(bins[:r0].sum()):
        raise ValueError("fully sampled levels contain more entries than nbr_samples")
    lower, upper = 0.0, 1.0
    while count_for(upper).sum() > nbr_samples and upper < 1e9:
        upper *= 2
    if count_for(upper).sum() > nbr_samples:
        raise ValueError("could not fit the requested sample count to exponential levels")
    for _ in range(100):
        midpoint = (lower + upper) / 2
        if count_for(midpoint).sum() > nbr_samples:
            lower = midpoint
        else:
            upper = midpoint
    counts = count_for(upper)
    delta = nbr_samples - int(counts.sum())
    if delta:
        density = np.exp(-((upper * level_index / (nbr_levels - r0)) ** a))
        raw = density * bins
        candidates = np.flatnonzero(counts < bins)
        order = candidates[np.argsort(-(raw - counts)[candidates], kind="stable")]
        if delta > len(order):
            raise RuntimeError("unable to correct exponential level rounding")
        counts[order[:delta]] += 1
    return cil_sp_from_shape(n, shape_function, scales, counts, rng=rng), "exp"


def cil_spf2_exp(
    n: int,
    nbr_samples: int,
    a: float,
    r0: int,
    nbr_levels: int,
    radius: float,
    p_norm: float,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Generate a centred exponential multilevel Fourier pattern."""

    shape_function = cil_shape_ball((n / 2 - 1, n / 2 - 1), radius, p_norm)
    indices, _ = cil_sp2_exp(n, nbr_samples, shape_function, a, r0, nbr_levels, rng=rng)
    return indices, f"f_exp{p_norm:g}"


def cil_sph2_exp(
    n: int,
    nbr_samples: int,
    a: float,
    r0: int,
    nbr_levels: int,
    radius: float,
    p_norm: float,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Generate a corner-centred exponential multilevel Walsh pattern."""

    shape_function = cil_shape_ball((0, 0), radius, p_norm)
    indices, _ = cil_sp2_exp(n, nbr_samples, shape_function, a, r0, nbr_levels, rng=rng)
    return indices, f"h_exp{p_norm:g}".replace(".", "_")


def cil_spf2_gcircle(
    n: int,
    nbr_samples: int,
    a: float,
    r0: int,
    nbr_levels: int,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Fourier exponential sampling in circular levels."""

    return cil_spf2_exp(n, nbr_samples, a, r0, nbr_levels, 1 / np.sqrt(2), 2, rng=rng)


def cil_spf2_gdiamond(
    n: int,
    nbr_samples: int,
    a: float,
    r0: int,
    nbr_levels: int,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Fourier exponential sampling in diamond-shaped levels."""

    return cil_spf2_exp(n, nbr_samples, a, r0, nbr_levels, 1, 1, rng=rng)


def cil_spf2_gsquare(
    n: int,
    nbr_samples: int,
    a: float,
    r0: int,
    nbr_levels: int,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Fourier exponential sampling in square levels."""

    return cil_spf2_exp(n, nbr_samples, a, r0, nbr_levels, 0.5, np.inf, rng=rng)


def cil_sph2_gcircle(
    n: int,
    nbr_samples: int,
    a: float,
    r0: int,
    nbr_levels: int,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Walsh exponential sampling in quarter-circular levels."""

    return cil_sph2_exp(n, nbr_samples, a, r0, nbr_levels, np.sqrt(2), 2, rng=rng)


def cil_sph2_gsquare(
    n: int,
    nbr_samples: int,
    a: float,
    r0: int,
    nbr_levels: int,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Walsh exponential sampling in corner-aligned square levels."""

    return cil_sph2_exp(n, nbr_samples, a, r0, nbr_levels, 1, np.inf, rng=rng)


def cil_spf2_power_law(
    n: int, nbr_samples: int, alpha: float, *, rng: RngLike = None
) -> tuple[NDArray[np.intp], str]:
    """Draw centred Fourier samples with power-law density."""

    indices, _ = cil_sp2_power_law(n, nbr_samples, alpha, (n / 2, n / 2), rng=rng)
    return indices, f"fpower_law_{alpha:g}"


def cil_sph2_power_law(
    n: int, nbr_samples: int, alpha: float, *, rng: RngLike = None
) -> tuple[NDArray[np.intp], str]:
    """Draw corner-centred Walsh samples with power-law density."""

    indices, _ = cil_sp2_power_law(n, nbr_samples, alpha, (1, 1), rng=rng)
    return indices, f"hpower_law_{alpha:g}"


def _two_level(
    n: int,
    nbr_samples: int,
    p_norm: float,
    r_factor: float,
    center: tuple[float, float],
    *,
    rng: RngLike,
) -> tuple[NDArray[np.intp], str]:
    _validate_sample_count(n, nbr_samples)
    if r_factor <= 0:
        raise ValueError("r_factor must be positive")
    target = round(nbr_samples / r_factor)
    if p_norm == np.inf:
        radius = round(np.sqrt(target)) / 2 if center[0] else round(np.sqrt(target))
    elif p_norm == 2:
        radius = np.sqrt((target if center[0] else 4 * target) / np.pi)
    elif p_norm == 1:
        radius = np.sqrt(target / 2) if center[0] else np.sqrt(target)
    else:
        raise ValueError("p_norm must be 1, 2, or infinity")
    mask = cil_shape(cil_shape_ball(center, radius, p_norm), n, 1)
    selected = np.flatnonzero(flatten_f(mask))
    generator = _rng(rng)
    if len(selected) > nbr_samples:
        selected = _sample_candidates(selected, nbr_samples, generator)
    elif len(selected) < nbr_samples:
        complement = np.setdiff1d(np.arange(n * n), selected, assume_unique=True)
        selected = np.concatenate(
            (selected, _sample_candidates(complement, nbr_samples - len(selected), generator))
        )
    return np.sort(selected), f"2level_l_{'inf' if np.isinf(p_norm) else int(p_norm)}"


def cil_spf2_2level(
    n: int,
    nbr_samples: int,
    p_norm: float = np.inf,
    r_factor: float = 2,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Fully sample a centred Fourier region, then sample its complement."""

    return _two_level(n, nbr_samples, p_norm, r_factor, (n / 2, n / 2), rng=rng)


def cil_sph2_2level(
    n: int,
    nbr_samples: int,
    p_norm: float = np.inf,
    r_factor: float = 2,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Fully sample a low-sequency Walsh region, then its complement."""

    return _two_level(n, nbr_samples, p_norm, r_factor, (0, 0), rng=rng)


def cil_spf2_power_law_2d_hlines(n: int, nbr_samples: int, alpha: float, *, rng: RngLike = None):
    """Sample complete horizontal Fourier lines with power-law weights."""

    if n % 2:
        raise ValueError("n must be even")
    nbr_lines = int(round(nbr_samples / n))
    if nbr_lines < 3 or nbr_lines > n:
        raise ValueError("the rounded number of lines must be between 3 and n")
    center_lines = np.array([n // 2 - 2, n // 2 - 1, n // 2], dtype=np.intp)
    candidates = np.setdiff1d(np.arange(n), center_lines)
    weights = 1 / np.maximum(1, np.abs(candidates - (n // 2 - 1))) ** alpha
    chosen = candidates[_weighted_choice(weights, nbr_lines - 3, _rng(rng))]
    rows = np.sort(np.concatenate((chosen, center_lines)))
    mask = np.zeros((n, n), dtype=bool)
    mask[rows, :] = True
    return np.flatnonzero(flatten_f(mask)), f"fpower_law_2d_hlines_{alpha:g}"


def cil_spf2_map(
    n: int, nbr_samples: int, function: Callable[[NDArray], NDArray], *, rng: RngLike = None
):
    """Generate a centred 2-D pattern by transforming uniform samples."""

    _validate_sample_count(n, nbr_samples)
    generator = _rng(rng)
    chosen: set[int] = set()
    center = n // 2
    while len(chosen) < nbr_samples:
        batch = max(32, nbr_samples - len(chosen))
        sign = generator.choice((-1, 1), size=(2, batch))
        values = np.asarray(function(generator.random((2, batch))), dtype=float)
        if values.shape != (2, batch) or np.any((values < 0) | (values > 1)):
            raise ValueError("function must map arrays from [0,1] into [0,1]")
        coordinates = center + sign * np.rint((n - 2) * values / 2).astype(int)
        coordinates = np.clip(coordinates, 0, n - 1)
        chosen.update((coordinates[0] + coordinates[1] * n).tolist())
    indices = np.asarray(sorted(chosen), dtype=np.intp)
    if len(indices) > nbr_samples:
        indices = np.sort(_sample_candidates(indices, nbr_samples, generator))
    return indices, "map"


def cil_spf2_spiral(n: int, nbr_samples: int, a: float = 0.5, b: float = 0.2):
    """Generate a discrete logarithmic-style Fourier spiral."""

    _validate_sample_count(n, nbr_samples)
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")

    def pattern(points_per_side: float) -> NDArray[np.intp]:
        """Build a Cartesian sampling pattern at the requested density."""
        count = max(2, int(round(points_per_side * n)))
        stop = (np.log(n / 2) / b) ** (1 / a)
        t = np.linspace(0, stop, count)
        radius = np.exp(b * t**a)
        x = np.clip(np.rint(radius * np.cos(t) + n / 2), 0, n - 1).astype(int)
        y = np.clip(np.rint(radius * np.sin(t) + n / 2), 0, n - 1).astype(int)
        return np.unique(x + y * n)

    lower, upper = 0.001, 1.0
    while len(pattern(upper)) < nbr_samples:
        upper *= 2
        if upper > 1e7:
            raise ValueError("could not generate the requested spiral size")
    for _ in range(60):
        midpoint = (lower + upper) / 2
        if len(pattern(midpoint)) < nbr_samples:
            lower = midpoint
        else:
            upper = midpoint
    indices = pattern(upper)
    return indices[:nbr_samples], "spiral"


def cil_spf2_pdf(
    n: int,
    nbr_samples: int,
    pdf: Callable[[NDArray], NDArray],
    *,
    rng: RngLike = None,
    grid_size: int = 4097,
):
    """Sample a centred 2-D pattern from a radial density on ``[0, 1]``."""

    _validate_sample_count(n, nbr_samples)
    if grid_size < 3:
        raise ValueError("grid_size must be at least 3")
    generator = _rng(rng)
    grid = np.linspace(0, 1, grid_size)
    weights = np.asarray(pdf(grid), dtype=float)
    if weights.shape != grid.shape or np.any(weights < 0) or np.any(~np.isfinite(weights)):
        raise ValueError("pdf must return finite nonnegative values with the input shape")
    cumulative = np.cumsum((weights[:-1] + weights[1:]) / 2)
    if cumulative[-1] <= 0:
        raise ValueError("pdf must have positive integral")
    cumulative = np.concatenate(([0.0], cumulative / cumulative[-1]))

    def draw(count: int) -> NDArray:
        """Draw continuous radii by inverse-transform sampling."""
        return np.interp(generator.random(count), cumulative, grid)

    chosen: set[int] = set()
    center = n // 2
    while len(chosen) < nbr_samples:
        batch = max(32, nbr_samples - len(chosen))
        radii = draw(2 * batch).reshape(2, batch)
        signs = generator.choice((-1, 1), size=(2, batch))
        coordinates = center + signs * np.rint(n * radii / 2).astype(int)
        coordinates = np.clip(coordinates, 0, n - 1)
        chosen.update((coordinates[0] + coordinates[1] * n).tolist())
    indices = np.asarray(sorted(chosen), dtype=np.intp)
    if len(indices) > nbr_samples:
        indices = np.sort(_sample_candidates(indices, nbr_samples, generator))
    return indices, "pdf"


def cil_spf2_radial_lines(n: int, nbr_samples: int, lines: int, all_samples: bool = True):
    """Generate radial Fourier lines crossing the centre of an image.

    The Python implementation ranks pixels by distance to the requested lines,
    which gives an exact sample count and avoids the boundary-growth dependency
    on MATLAB's Image Processing Toolbox.
    """

    _validate_sample_count(n, nbr_samples)
    if lines < 1:
        raise ValueError("lines must be positive")
    coordinate = np.arange(n) - (n - 1) / 2
    x, y = np.meshgrid(coordinate, coordinate, indexing="ij")
    angles = np.linspace(0, np.pi, lines, endpoint=False)
    distances = np.min(
        np.stack([np.abs(-np.sin(angle) * x + np.cos(angle) * y) for angle in angles]),
        axis=0,
    )
    order = np.argsort(flatten_f(distances), kind="stable")
    if all_samples:
        indices = np.sort(order[:nbr_samples].astype(np.intp))
    else:
        threshold = max(0.5, np.floor(nbr_samples / max(lines * n, 1)) / 2)
        indices = np.flatnonzero(flatten_f(distances <= threshold))
    return indices, "lines"


def cil_sph2_gauss(n: int, nbr_samples: int, full_levels: int = 0, *, rng: RngLike = None):
    """Generate a top-left half-normal Walsh sampling pattern."""

    _validate_sample_count(n, nbr_samples)
    side = 2**full_levels
    if side > n or side * side > nbr_samples:
        raise ValueError("fully sampled square exceeds n or nbr_samples")
    generator = _rng(rng)
    mask = np.zeros((n, n), dtype=bool)
    mask[:side, :side] = True
    while np.count_nonzero(mask) < nbr_samples:
        batch = max(32, nbr_samples - np.count_nonzero(mask))
        coordinates = np.rint(np.abs(generator.normal(size=(2, batch))) * n / 3).astype(int)
        coordinates = np.clip(coordinates, 0, n - 1)
        mask[coordinates[0], coordinates[1]] = True
    indices = np.flatnonzero(flatten_f(mask))
    if len(indices) > nbr_samples:
        fixed = np.flatnonzero(
            flatten_f(np.pad(np.ones((side, side), dtype=bool), ((0, n - side), (0, n - side))))
        )
        rest = np.setdiff1d(indices, fixed, assume_unique=True)
        indices = np.concatenate(
            (fixed, _sample_candidates(rest, nbr_samples - len(fixed), generator))
        )
    return np.sort(indices), "gauss"


def cil_compute_density_DAS_fourier(n: int, sparsity: ArrayLike, vm: int) -> NDArray[np.float64]:
    """Compute the Fourier/wavelet sparsity-dependent density matrix."""

    local = np.asarray(sparsity, dtype=float).reshape(-1)
    q_values = [0, 0.339, 0.636, 0.913, 1.177, 1.432, 1.682, 1.927, 2.168, 2.406]
    if not 1 <= vm <= len(q_values):
        raise ValueError("vm must lie between 1 and 10")
    q = q_values[vm - 1]
    levels = len(local)
    matrix = np.zeros((levels, levels), dtype=float)
    for k1 in range(levels):
        for k2 in range(k1, levels):
            value = sum(
                local[level] * 2 ** (-(2 * q + 1) * (k1 - level) - (2 * q + 1) * (k2 - level))
                for level in range(k1 + 1)
            )
            value += sum(
                local[level] * 2 ** (-(level - k1) - (2 * q + 1) * (k2 - level))
                for level in range(k1 + 1, k2 + 1)
            )
            value += sum(
                local[level] * 2 ** (-(level - k1) - (2 * vm + 1) * (level - k2))
                for level in range(k2 + 1, levels)
            )
            matrix[k1, k2] = matrix[k2, k1] = value
    matrix[:, 0] *= 2
    matrix[0, :] *= 2
    return matrix


def _frequency_bands(n: int, levels: int) -> list[NDArray[np.intp]]:
    j0 = int(round(np.log2(n))) - levels
    frequency = np.arange(-n // 2, n // 2)
    bands: list[NDArray[np.intp]] = []
    for level in range(levels):
        if level == 0:
            mask = (frequency >= -(2**j0)) & (frequency < 2**j0)
        else:
            lower, upper = 2 ** (j0 + level - 1), 2 ** (j0 + level)
            mask = ((frequency >= -upper) & (frequency < -lower)) | (
                (frequency >= lower) & (frequency < upper)
            )
        bands.append(np.flatnonzero(mask))
    return bands


def cil_spf2_DAS(n: int, nbr_samples: int, sparsity: ArrayLike, vm: int, *, rng: RngLike = None):
    """Generate sparsity-dependent multilevel Fourier samples."""

    local = np.asarray(sparsity).reshape(-1)
    levels = len(local)
    bands = _frequency_bands(n, levels)
    bounds = np.cumsum([len(band) for band in bands])
    density = cil_compute_density_DAS_fourier(n, local, vm)
    counts = cil_compute_nbr_samples_in_each_level(nbr_samples, density, bounds, bounds)
    generator = _rng(rng)
    samples: list[NDArray[np.intp]] = []
    for row_level, rows in enumerate(bands):
        for column_level, cols in enumerate(bands):
            candidates = flatten_f(rows[:, None] + cols[None, :] * n)
            samples.append(
                _sample_candidates(candidates, int(counts[row_level, column_level]), generator)
            )
    return np.sort(np.concatenate(samples)), "DAS"


def cil_sph2_multi(
    nbr_samples: int,
    density: ArrayLike,
    vertical_bounds: ArrayLike,
    horizontal_bounds: ArrayLike,
    *,
    rng: RngLike = None,
) -> NDArray[np.intp]:
    """Sample rectangular Walsh levels from the top-left corner."""

    bv = np.asarray(vertical_bounds, dtype=int).reshape(-1)
    bh = np.asarray(horizontal_bounds, dtype=int).reshape(-1)
    counts = cil_compute_nbr_samples_in_each_level(nbr_samples, density, bv, bh)
    row_edges = np.concatenate(([0], bv))
    col_edges = np.concatenate(([0], bh))
    n_rows = int(bv[-1])
    generator = _rng(rng)
    samples = []
    for row_level in range(len(bv)):
        rows = np.arange(row_edges[row_level], row_edges[row_level + 1])
        for column_level in range(len(bh)):
            cols = np.arange(col_edges[column_level], col_edges[column_level + 1])
            candidates = flatten_f(rows[:, None] + cols[None, :] * n_rows)
            samples.append(
                _sample_candidates(candidates, int(counts[row_level, column_level]), generator)
            )
    return np.sort(np.concatenate(samples))


def cil_sph2_DAS(n: int, nbr_samples: int, sparsity: ArrayLike, *, rng: RngLike = None):
    """Generate sparsity-dependent multilevel Walsh samples."""

    local = np.asarray(sparsity, dtype=float).reshape(-1)
    levels = len(local)
    j0 = int(round(np.log2(n))) - levels
    bounds = np.power(2, j0 + np.arange(1, levels + 1))
    density = np.zeros((levels, levels), dtype=float)
    for k1 in range(levels):
        for k2 in range(levels):
            if k1 > 0 and k2 > 0:
                density[k1, k2] = sum(
                    local[level] * 2 ** (-abs(level - k1) - abs(level - k2))
                    for level in range(levels)
                )
            elif k1 == 0 and k2 > 0:
                density[k1, k2] = sum(
                    4 * local[level] * 2 ** (-(level + 1) - abs(level - k2))
                    for level in range(levels)
                )
            elif k1 > 0 and k2 == 0:
                density[k1, k2] = sum(
                    4 * local[level] * 2 ** (-(level + 1) - abs(level - k1))
                    for level in range(levels)
                )
            else:
                density[k1, k2] = sum(
                    16 * local[level] * 2 ** (-2 * (level + 1)) for level in range(levels)
                )
    indices = cil_sph2_multi(nbr_samples, density, bounds, bounds, rng=rng)
    return indices, "DAS"


def cil_calculate_sparsities(image: ArrayLike, nres: int, vm: int = 4) -> NDArray[np.float64]:
    """Cumulative local sparsities for every global coefficient budget."""

    from .wavelets import wavelet_decompose2

    values = np.asarray(image, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("image must be square")
    norm = np.linalg.norm(values)
    values = values / norm if norm else values
    n = values.shape[0]
    j0 = int(round(np.log2(n))) - nres
    coefficients = np.abs(wavelet_decompose2(values, nres, f"db{vm}"))
    coefficients[coefficients <= 50 * np.finfo(float).eps] = 0
    order = np.argsort(coefficients)[::-1]
    order = order[coefficients[order] > 0]
    nonzero = len(order)
    capacities = np.empty(nres, dtype=int)
    capacities[0] = 4 * 2 ** (2 * j0)
    if nres > 1:
        capacities[1:] = 3 * 2 ** (2 * np.arange(j0 + 1, j0 + nres))
    edges = np.cumsum(capacities)
    levels = np.searchsorted(edges, order, side="right")
    result = np.zeros((nres, n * n), dtype=float)
    for level in range(nres):
        result[level, :nonzero] = np.cumsum(levels == level)
    if nonzero == 0:
        return result
    state = result[:, nonzero - 1].copy()
    weights = state / max(np.sum(state), 1)
    for budget in range(nonzero, n * n):
        remaining = capacities - state
        active = remaining > 1e-12
        allocation = weights * active
        if allocation.sum() == 0:
            result[:, budget:] = state[:, None]
            break
        allocation /= allocation.sum()
        state = np.minimum(state + allocation, capacities)
        deficit = (budget + 1) - state.sum()
        if deficit > 1e-10:
            active = capacities - state > 1e-12
            state[active] += deficit / np.count_nonzero(active)
            state = np.minimum(state, capacities)
        result[:, budget] = state
    return result


def _sample_nested_square_levels(
    n: int, nbr_samples: int, density: NDArray, levels: int, *, centred: bool, rng: RngLike
) -> NDArray[np.intp]:
    j0 = int(round(np.log2(n))) - levels
    bounds = 2 ** (j0 + np.arange(1, levels + 1))
    sizes = np.diff(np.concatenate(([0], bounds * bounds)))
    counts = np.zeros(levels, dtype=int)
    available = sizes.copy()
    target = density / density.sum() * nbr_samples
    counts[:] = np.minimum(np.floor(target).astype(int), available)
    while counts.sum() < nbr_samples:
        priority = target - counts
        priority[counts >= available] = -np.inf
        counts[int(np.argmax(priority))] += 1
    generator = _rng(rng)
    samples: list[NDArray[np.intp]] = []
    previous = np.zeros((n, n), dtype=bool)
    for bound, count in zip(bounds, counts, strict=True):
        current = np.zeros((n, n), dtype=bool)
        if centred:
            start = (n - bound) // 2
            current[start : start + bound, start : start + bound] = True
        else:
            current[:bound, :bound] = True
        candidates = np.flatnonzero(flatten_f(current & ~previous))
        samples.append(_sample_candidates(candidates, int(count), generator))
        previous = current
    return np.sort(np.concatenate(samples))


def cil_spf2_DIS(
    n: int, nbr_samples: int, sparsity: ArrayLike, vm: int = 4, *, rng: RngLike = None
):
    """Fourier density-dependent-in-sparsity multilevel sampling."""

    local = np.asarray(sparsity, dtype=float).reshape(-1)
    q_values = [0, 0.339, 0.636, 0.913, 1.177, 1.432, 1.682, 1.927, 2.168, 2.406]
    if not 1 <= vm <= len(q_values):
        raise ValueError("vm must lie between 1 and 10")
    q = q_values[vm - 1]
    density = np.empty(len(local), dtype=float)
    for k in range(len(local)):
        density[k] = local[k]
        density[k] += sum(2 ** (-2 * q * (k - level)) * local[level] for level in range(k))
        density[k] += sum(
            2 ** (-2 * (vm + 1) * (level - k)) * local[level] for level in range(k + 1, len(local))
        )
    return _sample_nested_square_levels(
        n, nbr_samples, density, len(local), centred=True, rng=rng
    ), "DIS"


def cil_sph2_DIS(n: int, nbr_samples: int, sparsity: ArrayLike, *, rng: RngLike = None):
    """Walsh density-dependent-in-sparsity multilevel sampling."""

    local = np.asarray(sparsity, dtype=float).reshape(-1)
    density = np.asarray(
        [
            np.sum(local[: k + 1])
            + sum(2 ** (-2 * (level - k)) * local[level] for level in range(k + 1, len(local)))
            for k in range(len(local))
        ]
    )
    return _sample_nested_square_levels(
        n, nbr_samples, density, len(local), centred=False, rng=rng
    ), "DIS"


def _sph1_rect(n: int, m: int, nbr_samples: int, j0: int, variant: int, rng: RngLike):
    if not 0 < nbr_samples <= n:
        raise ValueError("nbr_samples must lie in [1, n]")
    r = int(np.floor(np.log2(m) + 1e-13))
    first_power = j0 if variant in (1, 2) else j0 + 1
    split_power = r - 1 if variant in (1, 3) else r
    boundaries = [0, 2**first_power]
    boundaries.extend(2**power for power in range(first_power + 1, split_power + 1))
    boundaries.append(n)
    boundaries = np.unique(np.clip(boundaries, 0, n))
    sizes = np.diff(boundaries)
    counts = np.zeros(len(sizes), dtype=int)
    counts[0] = min(sizes[0], nbr_samples)
    remaining = nbr_samples - counts[0]
    while remaining:
        progress = False
        for level in range(1, len(sizes)):
            if counts[level] < sizes[level] and remaining:
                counts[level] += 1
                remaining -= 1
                progress = True
        if not progress:
            break
    generator = _rng(rng)
    indices: list[NDArray[np.intp]] = []
    scales: list[NDArray] = []
    for start, stop, count in zip(boundaries[:-1], boundaries[1:], counts, strict=True):
        selected = _sample_candidates(np.arange(start, stop), int(count), generator)
        indices.append(np.sort(selected))
        scales.append(np.full(count, np.sqrt((stop - start) / count) if count else 0))
    return np.concatenate(indices), np.concatenate(scales)


def cil_sph1_rect1(
    n: int, m: int, nbr_samples: int, j0: int, *, rng: RngLike = None
) -> tuple[NDArray[np.intp], NDArray]:
    """One-dimensional rectangular multilevel scheme, original variant 1."""

    return _sph1_rect(n, m, nbr_samples, j0, 1, rng)


def cil_sph1_rect2(
    n: int, m: int, nbr_samples: int, j0: int, *, rng: RngLike = None
) -> tuple[NDArray[np.intp], NDArray]:
    """One-dimensional rectangular multilevel scheme, original variant 2."""

    return _sph1_rect(n, m, nbr_samples, j0, 2, rng)


def cil_sph1_rect3(
    n: int, m: int, nbr_samples: int, j0: int, *, rng: RngLike = None
) -> tuple[NDArray[np.intp], NDArray]:
    """One-dimensional rectangular multilevel scheme, original variant 3."""

    return _sph1_rect(n, m, nbr_samples, j0, 3, rng)


def cil_spf2_DAS_randy(
    n: int, nbr_samples: int, sparsity_values: ArrayLike, vm: int = 4, *, rng: RngLike = None
):
    """Randy Bergman's DAS variant using a cumulative sparsity table."""

    values = np.asarray(sparsity_values)
    if values.ndim != 2:
        raise ValueError("sparsity_values must be a levels-by-budget matrix")
    budget = min(max(nbr_samples - 1, 0), values.shape[1] - 1)
    return cil_spf2_DAS(n, nbr_samples, values[:, budget], vm, rng=rng)


def cil_sph2_DAS_randy(
    n: int, nbr_samples: int, sparsity_values: ArrayLike, *, rng: RngLike = None
) -> tuple[NDArray[np.intp], str]:
    """Walsh DAS sampling from a cumulative local-sparsity table."""

    values = np.asarray(sparsity_values)
    budget = min(max(nbr_samples - 1, 0), values.shape[1] - 1)
    return cil_sph2_DAS(n, nbr_samples, values[:, budget], rng=rng)


def cil_spf2_DIS_randy(
    n: int,
    nbr_samples: int,
    sparsity_values: ArrayLike,
    vm: int = 4,
    *,
    rng: RngLike = None,
) -> tuple[NDArray[np.intp], str]:
    """Fourier DIS sampling from a cumulative local-sparsity table."""

    values = np.asarray(sparsity_values)
    budget = min(max(nbr_samples - 1, 0), values.shape[1] - 1)
    return cil_spf2_DIS(n, nbr_samples, values[:, budget], vm, rng=rng)


def cil_sph2_DIS_randy(
    n: int, nbr_samples: int, sparsity_values: ArrayLike, *, rng: RngLike = None
) -> tuple[NDArray[np.intp], str]:
    """Walsh DIS sampling from a cumulative local-sparsity table."""

    values = np.asarray(sparsity_values)
    budget = min(max(nbr_samples - 1, 0), values.shape[1] - 1)
    return cil_sph2_DIS(n, nbr_samples, values[:, budget], rng=rng)


# Backward-compatible names for algorithms whose MATLAB files were labelled old.
cil_sp2_exp_old = cil_sp2_exp
cil_spf2_exp_old = cil_spf2_exp
cil_spf2_square_old = cil_spf2_2level
cil_spf2_circle_old = cil_spf2_2level
cil_sph2_rect_old = cil_sph2_2level
