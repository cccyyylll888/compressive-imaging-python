import numpy as np
import pytest

from cilib import (
    cil_cont_radon_transform_ellipses,
    cil_op_binary_circulant_2d,
    cil_op_cont_radon_2d,
    cil_op_fastwht_2d,
    cil_op_fastwht_wavelet_2d,
    cil_op_fourier_2d,
    cil_op_fourier_wavelet_2d,
    cil_op_subs_fastwht_2d,
    cil_rgb_complex_image,
)


def _adjoint_error(operator, domain_size, range_size, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=domain_size) + 1j * rng.normal(size=domain_size)
    y = rng.normal(size=range_size) + 1j * rng.normal(size=range_size)
    return abs(np.vdot(operator(x, 1), y) - np.vdot(x, operator(y, 0)))


@pytest.mark.parametrize("kind", ["fourier", "hadamard", "sequency", "dyadic"])
def test_subsampled_operators_have_correct_adjoints(kind):
    n = 8
    indices = np.array([0, 2, 7, 11, 19, 31, 48, 63])
    if kind == "fourier":
        operator = lambda x, mode: cil_op_fourier_2d(x, mode, n, indices)
    else:
        operator = lambda x, mode: cil_op_subs_fastwht_2d(x, mode, n, indices, kind)
    assert _adjoint_error(operator, n * n, len(indices)) < 1e-10


def test_walsh_transform_is_unitary_for_all_orders():
    rng = np.random.default_rng(2)
    image = rng.normal(size=(8, 8))
    for order in ("hadamard", "sequency", "dyadic"):
        transformed = cil_op_fastwht_2d(image, order)
        recovered = cil_op_fastwht_2d(transformed, order, adjoint=True)
        np.testing.assert_allclose(recovered, image, atol=1e-12)


def test_circular_convolution_adjoint():
    rng = np.random.default_rng(3)
    n = 8
    spectrum = np.fft.fft2(rng.choice((-1, 1), size=(n, n)))
    indices = np.sort(rng.choice(n * n, 15, replace=False))
    operator = lambda x, mode: cil_op_binary_circulant_2d(x, mode, spectrum, indices)
    assert _adjoint_error(operator, n * n, len(indices)) < 1e-10


def test_matrix_radon_crop_adjoint():
    rng = np.random.default_rng(4)
    matrix = rng.normal(size=(15, 16))
    rows = [0, 2, 4]
    operator = lambda x, mode: cil_op_cont_radon_2d(x, mode, matrix, rows, (5, 3))
    assert _adjoint_error(operator, 16, 9) < 1e-10


def test_wavelet_composite_adjoints():
    pytest.importorskip("pywt")
    n, nres = 8, 2
    indices = np.array([0, 2, 7, 11, 19, 31, 48, 63])
    fourier = lambda x, mode: cil_op_fourier_wavelet_2d(x, mode, n, indices, nres, "db2")
    walsh = lambda x, mode: cil_op_fastwht_wavelet_2d(x, mode, n, indices, nres, "db2")
    assert _adjoint_error(fourier, n * n, len(indices)) < 1e-10
    assert _adjoint_error(walsh, n * n, len(indices)) < 1e-10


def test_analytic_ellipse_radon_and_complex_rgb():
    sinogram = cil_cont_radon_transform_ellipses([-0.5, 0, 0.5], [0, 90], [[1, 1, 0.5, 0, 0, 0]])
    assert sinogram.shape == (3, 2)
    assert np.all(sinogram >= 0)
    rgb = cil_rgb_complex_image(np.array([[1, 1j], [-1, -1j]]))
    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8
