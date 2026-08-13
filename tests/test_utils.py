import numpy as np
import pytest

from cilib import (
    cil_bisection,
    cil_clip_values,
    cil_compute_j0,
    cil_f1_linear,
    cil_f1_linear_inv,
    cil_generate_weights_2d,
    cil_get_wavedec2_s,
    cil_gradient_isotropic,
    cil_scale_to_01,
    cil_validate_sample_args,
)


def test_scale_clip_and_constant_input():
    np.testing.assert_allclose(cil_scale_to_01([2, 4, 6]), [0, 0.5, 1])
    np.testing.assert_array_equal(cil_scale_to_01([3, 3]), [0, 0])
    np.testing.assert_array_equal(cil_clip_values([-1, 1, 4], 0, 2), [0, 1, 2])


def test_fourier_linear_order_round_trip():
    matrix = np.arange(16).reshape(8, 2)
    np.testing.assert_array_equal(cil_f1_linear_inv(cil_f1_linear(matrix)), matrix)


def test_gradient_is_periodic():
    image = np.array([[0.0, 1.0], [2.0, 3.0]])
    gradient, magnitude = cil_gradient_isotropic(image)
    np.testing.assert_allclose(np.abs(gradient), magnitude)
    np.testing.assert_allclose(gradient[0, 0], 2 + 1j)


def test_bookkeeping_j0_weights_and_bisection():
    assert cil_compute_j0(4) == 4
    np.testing.assert_array_equal(cil_get_wavedec2_s(4, 2), [[4, 4], [4, 4], [8, 8], [16, 16]])
    assert cil_generate_weights_2d(8, [1, 4]).shape == (64,)
    assert cil_bisection(lambda x: x**2 - 2, 0, 2) == pytest.approx(np.sqrt(2), abs=1e-7)


def test_validate_sample_args():
    cil_validate_sample_args(np.zeros((8, 8)), 0, [0, 63])
    with pytest.raises(ValueError):
        cil_validate_sample_args(np.zeros((8, 7)), 0, [0])
    with pytest.raises(ValueError):
        cil_validate_sample_args(np.zeros((6, 6)), 0, [0])
    with pytest.raises(ValueError):
        cil_validate_sample_args(np.zeros((8, 8)), -1, [0])
