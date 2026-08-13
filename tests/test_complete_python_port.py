from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from cilib.continuous import cil_get_cont_fourier_wavelet_data, cil_op_cont_fourier_wavelet_2d
from cilib.frames import curvelet_frame, shearlet_frame
from cilib.imaging import cil_discrete_radon, cil_inverse_radon
from cilib.misc import generate_sensitivity_map, line_mask
from cilib.operators import cil_op_fourier_curvelet_2d
from cilib.sampling import cil_spf2_DIS, cil_sph1_rect2
from cilib.solvers import cil_bpdn_solver, cil_tv_prox

ROOT = Path(__file__).resolve().parents[1]


def _adjoint_error(operator, domain_size: int, range_size: int, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(domain_size) + 1j * rng.standard_normal(domain_size)
    y = rng.standard_normal(range_size) + 1j * rng.standard_normal(range_size)
    left = np.vdot(operator(x, 1), y)
    right = np.vdot(x, operator(y, 0))
    return float(abs(left - right) / max(abs(left), abs(right), 1))


def test_directional_frames_are_parseval_and_operator_is_adjoint():
    rng = np.random.default_rng(4)
    image = rng.standard_normal((16, 16))
    for frame in (
        curvelet_frame(16, scales=2, directions=4),
        shearlet_frame(16, scales=2, shears=1),
    ):
        reconstructed = frame.synthesis(frame.analysis(image))
        np.testing.assert_allclose(reconstructed.real, image, atol=1e-11)
    frame = curvelet_frame(8, scales=1, directions=4)
    indices = np.arange(0, 64, 3)
    operator = lambda x, mode: cil_op_fourier_curvelet_2d(x, mode, frame, indices)
    assert _adjoint_error(operator, frame.coefficient_size, len(indices)) < 1e-11


def test_continuous_fourier_wavelet_operator_is_adjoint():
    indices = np.arange(0, 16 * 16, 5)
    data = cil_get_cont_fourier_wavelet_data(16, 8, indices, 1, levels=3)
    operator = lambda x, mode: cil_op_cont_fourier_wavelet_2d(x, mode, data)
    assert _adjoint_error(operator, 64, len(indices)) < 1e-10


def test_bpdn_identity_and_tv_prox():
    truth = np.zeros(32)
    truth[[1, 8, 19]] = [2.0, -1.5, 0.75]
    identity = lambda x, mode: np.asarray(x)
    recovered = cil_bpdn_solver(truth, identity, 1e-3, iterations=480, lambda_iterations=20)
    assert np.linalg.norm(recovered - truth) < 5e-3
    noisy = np.zeros((24, 24))
    noisy[:, 12:] = 1
    noisy += np.random.default_rng(1).normal(scale=0.15, size=noisy.shape)
    denoised = cil_tv_prox(noisy, 0.12, iterations=80)
    tv = lambda x: np.sum(
        np.sqrt(np.diff(x, axis=0, append=x[-1:]) ** 2 + np.diff(x, axis=1, append=x[:, -1:]) ** 2)
    )
    assert tv(denoised) < tv(noisy)


def test_radon_mri_and_line_algorithms_have_expected_shapes():
    image = np.eye(16)
    angles = np.linspace(0, 180, 20, endpoint=False)
    sinogram = cil_discrete_radon(image, angles)
    reconstruction = cil_inverse_radon(sinogram, angles, 16)
    assert sinogram.shape[1] == len(angles)
    assert reconstruction.shape == image.shape
    sensitivity = generate_sensitivity_map(0.24, 0.24 / 16, 4, angular_samples=24)
    assert sensitivity.shape == (16, 16, 4)
    np.testing.assert_allclose(np.max(np.abs(sensitivity)), 1)
    full, half, full_indices, half_indices = line_mask(6, 16)
    assert full.shape == half.shape == (16, 16)
    assert len(full_indices) >= len(half_indices) > 0


def test_dis_and_one_dimensional_multilevel_sampling_counts():
    indices, label = cil_spf2_DIS(32, 180, [70, 40, 20, 10], 4, rng=0)
    assert label == "DIS"
    assert len(indices) == len(np.unique(indices)) == 180
    one_d, scales = cil_sph1_rect2(128, 64, 50, 2, rng=0)
    assert len(one_d) == len(scales) == 50
    assert len(np.unique(one_d)) == 50


def test_every_historical_matlab_path_has_a_python_destination():
    manifest = ROOT / "PYTHON_MIGRATION_MANIFEST.csv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 201
    assert len({row["matlab_path"] for row in rows}) == 201
    assert all((ROOT / row["python_path"]).is_file() for row in rows)
    from cilib.experiments import experiment_names

    mapped = {Path(row["matlab_path"]).stem for row in rows if row["kind"] == "experiment"}
    assert mapped == experiment_names()
    assert not list(ROOT.rglob("*.m")), "the completed port must contain no MATLAB source files"
