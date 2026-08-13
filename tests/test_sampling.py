import numpy as np

from cilib import (
    cil_compute_bin_sizes,
    cil_compute_density_DAS_fourier,
    cil_compute_nbr_samples_in_each_level,
    cil_shape,
    cil_shape_ball,
    cil_shape_ring,
    cil_sp2_exp,
    cil_sp2_power_law,
    cil_sp2_uniform,
    cil_sp_from_shape,
    cil_spf2_2level,
    cil_spf2_DAS,
    cil_spf2_map,
    cil_spf2_pdf,
    cil_spf2_power_law_2d_hlines,
    cil_spf2_radial_lines,
    cil_sph2_DAS,
    cil_sph2_gauss,
)


def _valid(indices, n, count):
    assert len(indices) == count
    assert len(np.unique(indices)) == count
    assert np.all((0 <= indices) & (indices < n * n))


def test_shapes_bins_and_level_sampling():
    ball = cil_shape_ball((8, 8), 1, np.inf)
    ring = cil_shape_ring((8, 8), 1, 3, 2)
    assert cil_shape(ball, 16, 1).sum() == 9
    assert cil_shape(ring, 16, 1).sum() > 0
    bins = cil_compute_bin_sizes(16, ball, [1, 2, 4])
    assert bins.sum() == 16**2
    counts = np.minimum(bins, [3, 5, 10, 20])
    indices = cil_sp_from_shape(16, ball, [1, 2, 4], counts, rng=10)
    _valid(indices, 16, int(counts.sum()))


def test_capacity_constrained_allocation_is_exact():
    density = np.array([[100.0, 2], [3, 1]])
    allocation = cil_compute_nbr_samples_in_each_level(19, density, [2, 4], [3, 5])
    np.testing.assert_array_less(allocation, np.array([[6, 4], [6, 4]]) + 1)
    assert allocation.sum() == 19


def test_basic_random_patterns_are_seeded_and_exact():
    a, _ = cil_sp2_uniform(16, 50, rng=2)
    b, _ = cil_sp2_uniform(16, 50, rng=2)
    np.testing.assert_array_equal(a, b)
    _valid(a, 16, 50)
    power, _ = cil_sp2_power_law(16, 50, 1.5, (8, 8), rng=3)
    _valid(power, 16, 50)
    two_level, _ = cil_spf2_2level(16, 50, 2, 2, rng=4)
    _valid(two_level, 16, 50)


def test_exponential_multilevel_pattern_is_exact():
    shape = cil_shape_ball((8, 8), 0.5, np.inf)
    indices, name = cil_sp2_exp(16, 100, shape, 1.0, 1, 4, rng=5)
    assert name == "exp"
    _valid(indices, 16, 100)


def test_map_pdf_lines_and_gaussian_patterns():
    mapped, _ = cil_spf2_map(16, 40, lambda x: 1 - x**0.5, rng=1)
    density, _ = cil_spf2_pdf(16, 40, lambda x: 1 - x, rng=1)
    radial, _ = cil_spf2_radial_lines(16, 40, 5)
    gaussian, _ = cil_sph2_gauss(16, 40, 1, rng=1)
    for indices in (mapped, density, radial, gaussian):
        _valid(indices, 16, 40)


def test_horizontal_lines_choose_whole_rows():
    indices, _ = cil_spf2_power_law_2d_hlines(16, 80, 1.0, rng=2)
    _valid(indices, 16, 80)
    rows, counts = np.unique(indices % 16, return_counts=True)
    assert len(rows) == 5
    np.testing.assert_array_equal(counts, 16)


def test_das_densities_and_patterns():
    sparsity = [2, 4, 8, 12]
    density = cil_compute_density_DAS_fourier(16, sparsity, 4)
    assert density.shape == (4, 4)
    np.testing.assert_allclose(density, density.T)
    fourier, _ = cil_spf2_DAS(16, 80, sparsity, 4, rng=3)
    walsh, _ = cil_sph2_DAS(16, 80, sparsity, rng=3)
    _valid(fourier, 16, 80)
    _valid(walsh, 16, 80)
