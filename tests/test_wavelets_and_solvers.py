import numpy as np
import pytest

from cilib import (
    cil_fista_solver,
    cil_fista_solver_weighted,
    cil_wave_ord_2d_image,
    cil_wave_ord_2d_leveled,
    wavelet_decompose2,
    wavelet_reconstruct2,
)


def test_fista_identity_has_closed_form_solution():
    measurements = np.array([-2.0, -0.2, 0.1, 3.0])
    identity = lambda x, mode: np.asarray(x)
    result = cil_fista_solver(measurements, identity, 5, 2.0, 0.4)
    expected = np.sign(measurements) * np.maximum(np.abs(measurements) - 0.2, 0)
    np.testing.assert_allclose(result, expected)


def test_weighted_fista_identity():
    measurements = np.array([1.0, 1.0])
    identity = lambda x, mode: np.asarray(x)
    result = cil_fista_solver_weighted(measurements, identity, [1.0, 2.0], 3, 2.0, 0.4)
    np.testing.assert_allclose(result, [0.8, 0.9])


def test_periodic_wavelet_and_display_order_round_trips():
    pytest.importorskip("pywt")
    rng = np.random.default_rng(2)
    image = rng.normal(size=(16, 16))
    coefficients = wavelet_decompose2(image, 3, "db2")
    recovered = wavelet_reconstruct2(coefficients, 16, 3, "db2")
    np.testing.assert_allclose(recovered, image, atol=1e-12)
    coefficient_image = cil_wave_ord_2d_image(coefficients, 16, 3)
    np.testing.assert_allclose(cil_wave_ord_2d_leveled(coefficient_image, 3), coefficients)
