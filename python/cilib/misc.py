"""Image, MRI, Radon, progress and compatibility utilities."""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse


def cil_argparse(
    defaults: Mapping[str, object] | None = None, /, **options: object
) -> dict[str, object]:
    """Merge CIlib reconstruction options using Python keyword arguments."""

    result = dict(defaults or {})
    aliases = {
        "spgl1_iterations": "iterations",
        "spgl1_verbosity": "verbosity",
    }
    allowed = {
        "wave_levels",
        "use_gpu",
        "nesta_mu",
        "nesta_verbose",
        "iterations",
        "verbosity",
        "measurement_noise",
        "regularization",
        "lipschitz",
        "rng",
    }
    for key, value in options.items():
        target = aliases.get(key, key)
        if target not in allowed:
            raise ValueError(f"unknown CIlib option: {key}")
        result[target] = value
    return result


def cil_local_sparsity(values: ArrayLike, epsilon: float) -> int:
    """Minimum number of largest entries carrying ``epsilon`` of the l2 norm."""

    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must lie in [0, 1]")
    magnitudes = np.sort(np.abs(np.asarray(values).reshape(-1)))[::-1]
    target = epsilon * np.linalg.norm(magnitudes)
    if target == 0:
        return 0
    cumulative = np.sqrt(np.cumsum(magnitudes * magnitudes))
    return int(np.searchsorted(cumulative, target, side="right") + 1)


def cil_progressbar(current: int, total: int, *, width: int = 32, stream=None) -> None:
    """Print a compact in-place progress bar."""

    if total <= 0:
        raise ValueError("total must be positive")
    stream = sys.stderr if stream is None else stream
    fraction = min(max(current / total, 0), 1)
    filled = int(round(width * fraction))
    end = "\n" if current >= total else "\r"
    print(f"[{'#' * filled}{'.' * (width - filled)}] {100 * fraction:6.2f}%", end=end, file=stream)


def cil_read_counter(path: str | Path) -> int:
    """Atomically-enough read and increment a small local integer counter."""

    counter_path = Path(path)
    try:
        value = int(counter_path.read_text(encoding="utf-8").strip())
    except (FileNotFoundError, ValueError):
        value = 0
    counter_path.write_text(f"{value + 1}\n", encoding="utf-8")
    return value


def generate_sensitivity_map(
    field_of_view: float | tuple[float, float] = 0.24,
    resolution: float | tuple[float, float] | None = None,
    coils: int | ArrayLike = 1,
    coil_radius: float = 0.04,
    coil_distance: float = 0.15,
    *,
    angular_samples: int = 60,
) -> NDArray:
    """Simulate complex circular MRI coil sensitivities by Biot-Savart law."""

    fov = np.broadcast_to(np.asarray(field_of_view, dtype=float), (2,))
    if resolution is None:
        resolution = fov / 128
    res = np.broadcast_to(np.asarray(resolution, dtype=float), (2,))
    if np.any(fov <= res):
        raise ValueError("field of view must be wider than the resolution")
    if np.isscalar(coils):
        angles = np.arange(int(coils)) * (2 * np.pi / int(coils))
    else:
        angles = np.asarray(coils, dtype=float).reshape(-1)
    x = np.arange(0, fov[0], res[0])
    y = np.arange(0, fov[1], res[1])
    x -= x[(len(x) - 1) // 2]
    y -= y[(len(y) - 1) // 2]
    xx, yy = np.meshgrid(y, x)
    theta = np.linspace(-np.pi, np.pi, angular_samples, endpoint=False)
    cos_theta = np.cos(theta)[None, None, :]
    output = np.empty((len(x), len(y), len(angles)), dtype=complex)
    dtheta = 2 * np.pi / angular_samples
    for index, alpha in enumerate(angles):
        xr = xx * np.cos(alpha) - yy * np.sin(alpha)
        yr = xx * np.sin(alpha) + yy * np.cos(alpha)
        numerator = np.exp(1j * alpha) * (
            -coil_radius
            + yr[..., None] * cos_theta
            - 1j * (coil_distance - xr[..., None]) * cos_theta
        )
        denominator = (
            (coil_distance - xr[..., None]) ** 2
            + yr[..., None] ** 2
            + coil_radius**2
            - 2 * coil_radius * yr[..., None] * cos_theta
        ) ** 1.5
        output[..., index] = dtheta * np.sum(numerator / denominator, axis=-1)
    maximum = np.max(np.abs(output))
    return output / maximum if maximum else output


GenerateSensitivityMap = generate_sensitivity_map


def line_mask(lines: int, n: int) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Return full and conjugate-reduced radial Fourier line masks."""

    if lines < 1 or n < 2:
        raise ValueError("lines must be positive and n at least 2")
    centred = np.zeros((n, n), dtype=bool)
    coordinates = np.arange(-n // 2 + 1, n // 2)
    centre = n // 2
    for theta in np.linspace(0, np.pi, lines, endpoint=False):
        if theta <= np.pi / 4 or theta > 3 * np.pi / 4:
            rows = np.rint(np.tan(theta) * coordinates).astype(int) + centre
            cols = coordinates + centre
        else:
            rows = coordinates + centre
            cols = np.rint(coordinates / np.tan(theta)).astype(int) + centre
        valid = (rows >= 0) & (rows < n) & (cols >= 0) & (cols < n)
        centred[rows[valid], cols[valid]] = True
    half = centred.copy()
    half[centre + 1 :, :] = False
    half[centre, centre:] = False
    full = np.fft.ifftshift(centred)
    half = np.fft.ifftshift(half)
    return (
        full,
        half,
        np.flatnonzero(full.reshape(-1, order="F")),
        np.flatnonzero(half.reshape(-1, order="F")),
    )


LineMask = line_mask


def generate_radon_matrix(
    n: int, angles: int | ArrayLike = 50, *, circle: bool = False
) -> sparse.csr_matrix:
    """Build the algebraic discretisation used by the book's Radon examples."""

    from .imaging import cil_discrete_radon

    theta = (
        np.linspace(0, 180, int(angles), endpoint=False)
        if np.isscalar(angles)
        else np.asarray(angles)
    )
    probe = cil_discrete_radon(np.zeros((n, n)), theta, circle=circle)
    rows: list[NDArray] = []
    cols: list[NDArray] = []
    data: list[NDArray] = []
    basis = np.zeros((n, n), dtype=float)
    for column in range(n * n):
        basis.reshape(-1, order="F")[column] = 1
        transformed = cil_discrete_radon(basis, theta, circle=circle).reshape(-1, order="F")
        basis.reshape(-1, order="F")[column] = 0
        nonzero = np.flatnonzero(transformed)
        rows.append(nonzero)
        cols.append(np.full(nonzero.size, column, dtype=int))
        data.append(transformed[nonzero])
    return sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(probe.size, n * n),
    ).tocsr()


Generate_radon_matrix = generate_radon_matrix


def _as_gray_uint8(image: ArrayLike | str | Path) -> NDArray:
    from PIL import Image

    pil = (
        Image.open(image).convert("L")
        if isinstance(image, (str, Path))
        else Image.fromarray(np.asarray(image)).convert("L")
    )
    return np.asarray(pil)


def cil_create_crop_image(
    images: Iterable[ArrayLike | str | Path],
    labels: Iterable[str],
    vertical: slice | ArrayLike,
    horizontal: slice | ArrayLike,
    font_size: int,
    pixel_border: int = 6,
) -> NDArray:
    """Crop, label and arrange four grayscale images in a 2-by-2 montage."""

    from PIL import Image, ImageDraw, ImageFont

    arrays = [_as_gray_uint8(image)[vertical, horizontal] for image in images]
    texts = list(labels)
    if len(arrays) != 4 or len(texts) != 4:
        raise ValueError("exactly four images and four labels are required")
    labelled: list[NDArray] = []
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    for array, label in zip(arrays, texts, strict=True):
        canvas = Image.fromarray(array).convert("L")
        draw = ImageDraw.Draw(canvas, "L")
        box = draw.textbbox((0, 0), label, font=font)
        width, height = box[2] - box[0], box[3] - box[1]
        xy = (max(0, canvas.width - width - 2), max(0, canvas.height - height - 2))
        draw.rectangle((xy[0] - 2, xy[1] - 2, canvas.width, canvas.height), fill=220)
        draw.text(xy, label, fill=0, font=font)
        labelled.append(np.asarray(canvas))
    height, width = labelled[0].shape
    output = np.full((2 * height + pixel_border, 2 * width + pixel_border), 255, dtype=np.uint8)
    output[:height, :width] = labelled[0]
    output[:height, width + pixel_border :] = labelled[1]
    output[height + pixel_border :, :width] = labelled[2]
    output[height + pixel_border :, width + pixel_border :] = labelled[3]
    return output


def cil_add_text_to_brain(image: ArrayLike, text: str = "CAN U SEE IT?") -> NDArray:
    """Place the hidden-message annotation used by the brain experiment."""

    from PIL import Image, ImageDraw, ImageFont

    array = np.asarray(image)
    canvas = Image.fromarray(array)
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", max(8, round(min(canvas.size) / 110)))
    except OSError:
        font = ImageFont.load_default()
    position = (round(canvas.width * 0.75), round(canvas.height * 0.77))
    fill = 255 if array.ndim == 2 else (255,) * array.shape[2]
    draw.text(position, text, fill=fill, font=font)
    return np.asarray(canvas)
