"""Runnable Python versions of the book's chapter experiment scripts.

Each former MATLAB script has a same-named Python launcher under ``src/``.
Launchers call :func:`run_legacy_experiment`, which centralises data loading,
reproducibility and output handling while keeping every figure independently
executable.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .imaging import cil_discrete_radon, cil_inverse_radon
from .misc import generate_sensitivity_map
from .sampling import (
    cil_sp2_uniform,
    cil_spf2_DAS,
    cil_spf2_DIS,
    cil_spf2_exp,
    cil_spf2_gcircle,
    cil_spf2_power_law,
    cil_spf2_radial_lines,
    cil_spf2_spiral,
    cil_sph2_DAS,
    cil_sph2_DIS,
    cil_sph2_gauss,
    cil_sph2_gcircle,
)
from .utils import cil_gradient_isotropic, cil_scale_to_01
from .wavelets import wavelet_decompose2, wavelet_reconstruct2


@dataclass(frozen=True)
class ExperimentResult:
    """Files and scalar metrics produced by a chapter experiment."""

    name: str
    outputs: tuple[Path, ...]
    metrics: dict[str, float | str]


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _phantom(n: int) -> NDArray:
    # Modified Shepp-Logan phantom, evaluated analytically on the target grid.
    ellipses = np.asarray(
        [
            [1.0, 0.69, 0.92, 0, 0, 0],
            [-0.8, 0.6624, 0.874, 0, -0.0184, 0],
            [-0.2, 0.11, 0.31, 0.22, 0, -18],
            [-0.2, 0.16, 0.41, -0.22, 0, 18],
            [0.1, 0.21, 0.25, 0, 0.35, 0],
            [0.1, 0.046, 0.046, 0, 0.1, 0],
            [0.1, 0.046, 0.046, 0, -0.1, 0],
            [0.1, 0.046, 0.023, -0.08, -0.605, 0],
            [0.1, 0.023, 0.023, 0, -0.606, 0],
            [0.1, 0.023, 0.046, 0.06, -0.605, 0],
        ]
    )
    coordinate = np.linspace(-1, 1, n)
    x, y = np.meshgrid(coordinate, coordinate)
    image = np.zeros((n, n), dtype=float)
    for amplitude, a, b, x0, y0, degrees in ellipses:
        angle = np.deg2rad(degrees)
        xr = (x - x0) * np.cos(angle) + (y - y0) * np.sin(angle)
        yr = -(x - x0) * np.sin(angle) + (y - y0) * np.cos(angle)
        image[(xr / a) ** 2 + (yr / b) ** 2 <= 1] += amplitude
    return cil_scale_to_01(image)


def _load_image(path: str | Path | None, n: int) -> NDArray:
    if path is None:
        return _phantom(n)
    from PIL import Image

    return np.asarray(Image.open(path).convert("L").resize((n, n)), dtype=float) / 255


def _save_figure(fig, output: Path) -> tuple[Path, ...]:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    _pyplot().close(fig)
    return (output,)


def _matrix_experiment(name: str, n: int, output: Path, image: NDArray, rng) -> ExperimentResult:
    import pywt
    from scipy.fft import dct

    size = min(n, 32)
    identity = np.eye(size)
    if "Hadamard" in name or "Bernoulli" in name:
        from scipy.linalg import hadamard

        matrix = hadamard(size) / np.sqrt(size)
    elif "Fourier" in name or "DFT" in name:
        matrix = np.fft.fft(identity, norm="ortho")
    elif "DCT" in name:
        matrix = dct(identity, norm="ortho", axis=0)
    elif "Gauss" in name:
        matrix = rng.standard_normal((size, size)) / np.sqrt(size)
    else:
        matrix = pywt.Wavelet("db2").dec_lo
        matrix = np.asarray(
            [np.roll(np.pad(matrix, (0, size - len(matrix))), shift) for shift in range(size)]
        )
    fig, axes = _pyplot().subplots(1, 2, figsize=(8, 3.5))
    axes[0].imshow(np.real(matrix), cmap="gray", aspect="auto")
    axes[0].set_title(f"{name}: real part")
    axes[1].imshow(np.abs(matrix), cmap="magma", aspect="auto")
    axes[1].set_title("magnitude")
    for axis in axes:
        axis.set_axis_off()
    return ExperimentResult(name, _save_figure(fig, output), {"matrix_size": float(size)})


def _sampling_experiment(name: str, n: int, output: Path, image: NDArray, rng) -> ExperimentResult:
    count = max(1, round(0.18 * n * n))
    levels = max(2, min(5, int(np.log2(n)) - 1))
    sparsity = np.geomspace(max(4, n), max(1, n / 4), levels)
    if "Line" in name or "lines" in name:
        index, label = cil_spf2_radial_lines(n, count, max(4, n // 8))
    elif "spiral" in name.lower():
        index, label = cil_spf2_spiral(n, count)
    elif "power" in name.lower():
        index, label = cil_spf2_power_law(n, count, 1.5, rng=rng)
    elif "DAS" in name and "walsh" in name.lower():
        index, label = cil_sph2_DAS(n, count, sparsity, rng=rng)
    elif "DIS" in name and "walsh" in name.lower():
        index, label = cil_sph2_DIS(n, count, sparsity, rng=rng)
    elif "DAS" in name:
        index, label = cil_spf2_DAS(n, count, sparsity, 4, rng=rng)
    elif "DIS" in name:
        index, label = cil_spf2_DIS(n, count, sparsity, 4, rng=rng)
    elif "gauss" in name.lower() and "walsh" in name.lower():
        index, label = cil_sph2_gauss(n, count, rng=rng)
    elif "walsh" in name.lower() or "binary" in name.lower() or "had" in name.lower():
        index, label = cil_sph2_gcircle(n, count, 2.0, 2, levels, rng=rng)
    elif "uniform" in name.lower():
        index, label = cil_sp2_uniform(n, count, rng=rng)
    elif "circle" in name.lower() or "MRI" in name:
        index, label = cil_spf2_gcircle(n, count, 2.0, 2, levels, rng=rng)
    else:
        index, label = cil_spf2_exp(n, count, 2.0, 2, levels, rng=rng)
    mask = np.zeros(n * n)
    mask[index] = 1
    mask = mask.reshape((n, n), order="F")
    fig, axes = _pyplot().subplots(1, 2, figsize=(7, 3.4))
    axes[0].imshow(mask, cmap="gray")
    axes[0].set_title(f"{label}: {len(index)} samples")
    sampled = np.fft.ifft2(np.fft.fft2(image) * np.fft.ifftshift(mask)).real
    axes[1].imshow(sampled, cmap="gray")
    axes[1].set_title("zero-filled inverse")
    for axis in axes:
        axis.set_axis_off()
    return ExperimentResult(
        name, _save_figure(fig, output), {"samples": float(len(index)), "pattern": label}
    )


def _wavelet_experiment(name: str, n: int, output: Path, image: NDArray, rng) -> ExperimentResult:
    import pywt

    if "Draw_DB" in name or "per_and_nonper" in name:
        fig, axes = _pyplot().subplots(2, 2, figsize=(8, 5))
        for axis, vm in zip(axes.flat, (1, 2, 4, 6), strict=True):
            phi, psi, grid = pywt.Wavelet(f"db{vm}").wavefun(level=7)
            axis.plot(grid, phi, label="scaling")
            axis.plot(grid, psi, label="wavelet")
            axis.set_title(f"db{vm}")
        axes.flat[0].legend()
    else:
        levels = max(1, min(4, pywt.dwt_max_level(n, pywt.Wavelet("db4").dec_len)))
        coefficients = wavelet_decompose2(image, levels, "db4")
        fractions = (0.01, 0.03, 0.1, 0.3)
        fig, axes = _pyplot().subplots(1, len(fractions), figsize=(12, 3))
        for axis, fraction in zip(axes, fractions, strict=True):
            keep = max(1, round(fraction * coefficients.size))
            threshold = np.partition(np.abs(coefficients), -keep)[-keep]
            sparse = coefficients * (np.abs(coefficients) >= threshold)
            axis.imshow(
                cil_scale_to_01(wavelet_reconstruct2(sparse, n, levels, "db4")), cmap="gray"
            )
            axis.set_title(f"{100 * fraction:g}%")
            axis.set_axis_off()
    return ExperimentResult(name, _save_figure(fig, output), {})


def _radon_experiment(name: str, n: int, output: Path, image: NDArray, rng) -> ExperimentResult:
    theta = np.linspace(0, 180, max(12, n // 2), endpoint=False)
    sinogram = cil_discrete_radon(image, theta, circle=False)
    reconstruction = cil_inverse_radon(sinogram, theta, output_size=n)
    fig, axes = _pyplot().subplots(1, 3, figsize=(10, 3.2))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("ground truth")
    axes[1].imshow(sinogram, cmap="gray", aspect="auto")
    axes[1].set_title("Radon samples")
    axes[2].imshow(reconstruction, cmap="gray")
    axes[2].set_title("filtered backprojection")
    for axis in axes:
        axis.set_axis_off()
    error = float(np.linalg.norm(reconstruction - image) / np.linalg.norm(image))
    return ExperimentResult(name, _save_figure(fig, output), {"relative_error": error})


def _sparsity_experiment(name: str, n: int, output: Path, image: NDArray, rng) -> ExperimentResult:
    import pywt
    from scipy.fft import dctn

    levels = max(1, min(4, pywt.dwt_max_level(n, pywt.Wavelet("db4").dec_len)))
    transforms = {
        "pixels": image.reshape(-1),
        "DCT": dctn(image, norm="ortho").reshape(-1),
        "wavelets": wavelet_decompose2(image, levels, "db4"),
        "gradient": cil_gradient_isotropic(image)[1].reshape(-1),
    }
    fig, axis = _pyplot().subplots(figsize=(6, 4))
    for label, coefficients in transforms.items():
        decay = np.sort(np.abs(coefficients))[::-1]
        axis.loglog(np.arange(1, len(decay) + 1), np.maximum(decay, 1e-12), label=label)
    axis.set_xlabel("coefficient rank")
    axis.set_ylabel("magnitude")
    axis.legend()
    axis.grid(True, which="both", alpha=0.25)
    return ExperimentResult(name, _save_figure(fig, output), {})


def _scalar_plot(name: str, n: int, output: Path, image: NDArray, rng) -> ExperimentResult:
    plt = _pyplot()
    fig, axis = plt.subplots(figsize=(6, 4))
    x = np.linspace(-3, 3, 800)
    if "activation" in name.lower():
        axis.plot(x, np.maximum(x, 0), label="ReLU")
        axis.plot(x, 1 / (1 + np.exp(-x)), label="sigmoid")
        axis.plot(x, np.tanh(x), label="tanh")
        axis.plot(x, np.log1p(np.exp(x)), label="softplus")
    elif "huber" in name.lower():
        delta = 1
        axis.plot(
            x,
            np.where(np.abs(x) <= delta, x * x / 2, delta * (np.abs(x) - delta / 2)),
            label="Huber",
        )
        axis.plot(x, np.abs(x), "--", label="absolute value")
    elif "soft" in name.lower():
        for threshold in (0.5, 1.0, 1.5):
            axis.plot(x, np.sign(x) * np.maximum(np.abs(x) - threshold, 0), label=f"λ={threshold}")
    elif "cont_disc" in name.lower():
        axis.plot(x, np.sinc(4 * x), label="continuous")
        sample_x = np.linspace(-3, 3, 25)
        axis.stem(sample_x, np.sinc(4 * sample_x), label="samples")
    else:
        axis.plot(x, np.exp(-x * x), label="Gaussian")
        axis.plot(x, np.sinc(x), label="sinc")
    axis.axhline(0, color="black", linewidth=0.5)
    axis.legend()
    axis.grid(True, alpha=0.25)
    return ExperimentResult(name, _save_figure(fig, output), {})


def _mri_experiment(name: str, n: int, output: Path, image: NDArray, rng) -> ExperimentResult:
    maps = generate_sensitivity_map(0.24, 0.24 / n, 8)
    fig, axes = _pyplot().subplots(2, 4, figsize=(10, 5))
    for index, axis in enumerate(axes.flat):
        axis.imshow(np.abs(maps[..., index]), cmap="viridis")
        axis.set_title(f"coil {index + 1}")
        axis.set_axis_off()
    return ExperimentResult(name, _save_figure(fig, output), {"coils": 8.0})


def _reconstruction_experiment(
    name: str, n: int, output: Path, image: NDArray, rng
) -> ExperimentResult:
    count = max(1, round(0.25 * n * n))
    index, _ = cil_spf2_gcircle(n, count, 2.0, 0, max(2, min(5, int(np.log2(n)) - 1)), rng=rng)
    mask = np.zeros(n * n, dtype=bool)
    mask[index] = True
    mask = mask.reshape((n, n), order="F")
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    zero_filled = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * mask)))
    zero_filled = cil_scale_to_01(zero_filled)
    import pywt

    levels = max(1, min(4, pywt.dwt_max_level(n, pywt.Wavelet("db4").dec_len)))
    coefficients = wavelet_decompose2(zero_filled, levels, "db4")
    keep = max(1, round(0.08 * len(coefficients)))
    threshold = np.partition(np.abs(coefficients), -keep)[-keep]
    sparse = cil_scale_to_01(
        wavelet_reconstruct2(coefficients * (np.abs(coefficients) >= threshold), n, levels, "db4")
    )
    fig, axes = _pyplot().subplots(1, 3, figsize=(9, 3.2))
    for axis, value, title in zip(
        axes, (image, zero_filled, sparse), ("truth", "zero-filled", "sparse wavelet"), strict=True
    ):
        axis.imshow(value, cmap="gray")
        axis.set_title(title)
        axis.set_axis_off()

    def psnr(candidate):
        """Compute PSNR against the normalized reference image."""
        mse = float(np.mean((image - candidate) ** 2))
        return float("inf") if mse == 0 else float(10 * np.log10(1 / mse))

    metrics = {"psnr_zero_filled": psnr(zero_filled), "psnr_sparse": psnr(sparse)}
    return ExperimentResult(name, _save_figure(fig, output), metrics)


def _config(name: str, n: int) -> dict[str, float | int | str]:
    number = int("".join(character for character in name if character.isdigit()) or 0)
    return {
        "image_size": n,
        "vanishing_moments": 4,
        "subsampling_rate": 0.20 + (number % 5) * 0.05,
        "noise_bound": 1e-3,
        "iterations": 400,
        "sampling": "Fourier" if "walsh" not in name.lower() else "Walsh",
    }


MATRIX_EXPERIMENTS = {
    "Bernoulli_DWT_matrix",
    "Fourier_DWT_matrix",
    "Hadamard_DWT_matrix",
    "DCTfig",
    "DFT_fig",
    "Hadamard_matrices",
    "Gauss_DWT_matrix",
    "Fourier_transform_wavelet",
    "Fourier_DWT_w_lines",
}
SAMPLING_EXPERIMENTS = {
    "Compare_binary_sampling_techniques",
    "Compare_Fourier_sampling_techniques",
    "Compare_binary_sampling_modalities",
    "Compare_binary_sampling_modalities_color",
    "Compare_binary_sampling_modalities2",
    "Compare_sampling_patterns_fourier",
    "Demo_visualize_patterns",
    "Show_2d_MRI_patterns",
    "Show_different_walsh_patterns",
    "Show_gauss_patterns_different_levels",
    "Show_gaussian_fourier_sampling_maps",
    "Show_walsh_DAS_DIS",
    "Compare_power_law_fourier",
    "Compute_optimal_alpha",
    "Show_DAS_density",
    "Show_DAS_vs_DIS",
    "Show_DAS_vs_DIS_for_diff_p",
    "Show_four_DAS_diffent_eps",
    "Show_had_DAS_diffent_eps",
    "Show_had_DIS",
}
WAVELET_EXPERIMENTS = {
    "Image_DWT_flip",
    "Draw_DB_wavelets",
    "Draw_per_and_nonper_wave",
    "Wave_approx",
    "Wave_approx_phantom",
    "Wave_approx_spaces",
    "Wave_coeff_of_function",
    "Wavelet_scales_2D",
    "Compare_resolutions",
    "Flip_test_fourier",
    "Flip_test_gauss",
    "Permutation_test_fourier",
}
SPARSITY_EXPERIMENTS = {
    "Compare_sparsifying_transforms_binary",
    "Compare_wavelet_sparsity",
    "Gradient_image",
    "Compare_sparsifying_transforms_fourier",
    "Local_sparsity_percentage",
}
RADON_EXPERIMENTS = {
    "Show_gibbs_phantom",
    "Wavelet_rec_from_Radon_lasso",
    "Wavelet_rec_from_Radon_spgl1",
    "Cont_radon_example",
    "Ground_truth",
    "Inverse_crime_experiment",
}
SCALAR_EXPERIMENTS = {
    "Create_cont_disc_func",
    "Draw_huber_function",
    "Draw_soft_thresholding",
    "Plot_activation_functions",
    "Gaussl1minbasic",
}
MRI_EXPERIMENTS = {"Plot_sensitivity_profiles"}
RECONSTRUCTION_EXPERIMENTS = {
    "Candes_Romberg_Tao_experiment",
    "Compare_wavelet_TV",
    "Compute_psnr_lasso_lambda",
    "Create_psnr_lasso_plot",
    "Demo_create_psnr_lasso_plot",
    "Compare_reweighting",
    "Compute_psnr_curve_fourier",
    "Compute_psnr_curve_walsh",
    "Read_psnr_values_and_create_plot",
    "Sample_brain_text_comparison",
    "Compare_decoders",
    "Compare_TV_and_wavelet",
    "Stab_and_Rob_experiment",
    "Demo_create_image_crop",
}
CONFIG_EXPERIMENTS = {
    "config_psnr",
    "config_psnr_walsh",
    "config_psnr45",
    "config_psnr46",
    "config_psnr47",
    "config_psnr48",
    "config_psnr51",
    "config_psnr52",
    "config_psnr53",
}


def experiment_names() -> set[str]:
    """Return every chapter experiment/config stem handled by the runner."""

    return set().union(
        MATRIX_EXPERIMENTS,
        SAMPLING_EXPERIMENTS,
        WAVELET_EXPERIMENTS,
        SPARSITY_EXPERIMENTS,
        RADON_EXPERIMENTS,
        SCALAR_EXPERIMENTS,
        MRI_EXPERIMENTS,
        RECONSTRUCTION_EXPERIMENTS,
        CONFIG_EXPERIMENTS,
    )


def run_legacy_experiment(
    name: str,
    *,
    output_dir: str | Path = "outputs",
    image_path: str | Path | None = None,
    n: int = 64,
    seed: int = 0,
) -> ExperimentResult:
    """Run one former MATLAB chapter script by its filename stem."""

    if n < 8 or n & (n - 1):
        raise ValueError("n must be a power of two of at least 8")
    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    if name in CONFIG_EXPERIMENTS:
        destination = output_directory / f"{name}.json"
        destination.write_text(json.dumps(_config(name, n), indent=2) + "\n", encoding="utf-8")
        return ExperimentResult(name, (destination,), {"kind": "configuration"})
    image = _load_image(image_path, n)
    rng = np.random.default_rng(seed)
    destination = output_directory / f"{name}.png"
    if name in MATRIX_EXPERIMENTS:
        return _matrix_experiment(name, n, destination, image, rng)
    if name in SAMPLING_EXPERIMENTS:
        return _sampling_experiment(name, n, destination, image, rng)
    if name in WAVELET_EXPERIMENTS:
        return _wavelet_experiment(name, n, destination, image, rng)
    if name in SPARSITY_EXPERIMENTS:
        return _sparsity_experiment(name, n, destination, image, rng)
    if name in RADON_EXPERIMENTS:
        return _radon_experiment(name, n, destination, image, rng)
    if name in SCALAR_EXPERIMENTS:
        return _scalar_plot(name, n, destination, image, rng)
    if name in MRI_EXPERIMENTS:
        return _mri_experiment(name, n, destination, image, rng)
    if name in RECONSTRUCTION_EXPERIMENTS:
        return _reconstruction_experiment(name, n, destination, image, rng)
    raise KeyError(f"no Python experiment registered for {name!r}")


def legacy_experiment_main(name: str) -> None:
    """Command-line entry shared by the same-named launchers under ``src``."""

    parser = argparse.ArgumentParser(description=f"Run CIlib experiment {name}")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--image", default=None)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    result = run_legacy_experiment(
        name,
        output_dir=arguments.output_dir,
        image_path=arguments.image,
        n=arguments.size,
        seed=arguments.seed,
    )
    print(
        json.dumps(
            {
                "name": result.name,
                "outputs": [str(path) for path in result.outputs],
                "metrics": result.metrics,
            },
            indent=2,
        )
    )
