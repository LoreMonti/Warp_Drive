# ==========================================================
# Tests for the inference of an acoustic pocket from its spectra
#
# The scattering behind it is tested in test_acoustic.py. These pin the
# covariance of the data against noise driven through the pocket in time
# and against the steady comb; the statistics, i.e. the noise law and the
# Fisher information against the curvature of the likelihood; a fit that
# recovers a pocket and scatters as the bound says; and how far the data
# tell one shape of the edge from another.
#
# Author: Lorenzo Monti
# ==========================================================

import itertools

import numpy as np
import pytest

from warpdrive.acoustic import BogoliubovPocket
from warpdrive.inference import PocketExperiment

TRUTH = np.array([2.0, 40.0, 6.0, 0.0])
RADII = (20.0, 30.0, 36.0)
GRID = list(itertools.product((1.9, 2.0, 2.1), (37.0, 39.0, 41.0, 43.0),
                              (4.0, 8.0)))


@pytest.fixture(scope="module")
def comb():
    return PocketExperiment(320.0)


@pytest.fixture(scope="module")
def full():
    return PocketExperiment(320.0, radii=RADII)


@pytest.fixture(scope="module")
def starts(comb):
    return comb.scan(GRID)


def _relative(matrix, reference):
    scale = np.sqrt(np.diag(reference).real)
    return np.abs(matrix - reference) / scale[:, None] / scale


def test_a_record_resolves_multiples_of_its_inverse(comb, full):
    """2 pi / T apart, all inside the band; one spectrum per point."""

    np.testing.assert_allclose(np.diff(comb.omegas), 2.0 * np.pi / 320.0)
    assert comb.omegas[0] >= 0.03 and comb.omegas[-1] <= 0.25
    assert full.spectra(TRUTH).shape == (4, comb.omegas.size)
    np.testing.assert_allclose(full.spectra(TRUTH)[0],
                               comb.spectra(TRUTH)[0], rtol=1e-9)


def test_covariance_is_that_of_noise_driven_through_the_pocket():
    """
    White noise enters from t = 0 on, is convolved with the response of
    each partial wave and Fourier transformed over the record, step by
    step in time. The average of the products of the amplitudes must be
    the covariance, off-diagonal terms included. They differ by 4% at
    most, in how the smeared arrival of the front is cut at t = 0.
    """

    model = PocketExperiment(160.0, radii=(18.0,))
    theta = np.array([2.0, 20.0, 6.0, 0.0])
    g = model._response(theta)
    early = model._early
    n = g.shape[-1] - early
    dt = 160.0 / n
    lag = np.arange(n)[:, None] - np.arange(n) + early
    causal = np.where(lag >= 0, g[..., np.maximum(lag, 0)], 0.0)
    clock = np.exp(1j * np.outer(model.omegas, dt * (np.arange(n) + 0.5)))
    gain = np.einsum("jt,pmts->pjms", clock, causal, optimize=True)
    gain = gain.reshape(model.size, -1) * dt / np.sqrt(160.0)

    rng = np.random.default_rng(3)
    shape = (gain.shape[1], 40000)
    noise = (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    seen = np.einsum("is,sr->ir", gain, noise * np.sqrt(0.5 * dt),
                     optimize=True)
    average = np.einsum("ir,jr->ij", seen, seen.conj(),
                        optimize=True) / shape[1]
    average += model.noise * np.eye(model.size)
    expected = model.covariance(theta)
    assert _relative(average, expected).max() < 0.05
    # neither points nor frequencies are independent
    off = _relative(expected * (1.0 - np.eye(model.size)), expected)
    assert off.max() > 0.3


def test_a_long_record_shows_the_steady_comb():
    """
    Over many round trips the switch-on is forgotten: the spectrum at the
    centre is the steady comb smoothed by the record, computed in
    acoustic.py from the interior weight without any time dependence.
    """

    long = PocketExperiment(3200.0, band=(0.1, 0.2))
    theta = np.array([2.0, 20.0, 6.0, 0.0])
    pocket = BogoliubovPocket(long.metric(theta), 1.0, 1.0, 1.0, 150)
    grid = np.linspace(0.06, 0.24, 1801)
    steady = np.interp(long.omegas, grid,
                       pocket.measured_spectrum(grid, 3200.0))
    np.testing.assert_allclose(long.spectra(theta)[0] - long.noise, steady,
                               rtol=0.05)


def test_amplitude_scales_the_signal_and_not_the_noise(comb):
    louder = TRUTH + [0.0, 0.0, 0.0, np.log(3.0)]
    np.testing.assert_allclose(comb.spectra(louder) - comb.noise,
                               3.0 * (comb.spectra(TRUTH) - comb.noise))


def test_simulated_data_follow_a_wishart_law(comb):
    """Mean C, and variance C_ii C_jj / N for every entry."""

    data = comb.simulate(TRUTH, np.random.default_rng(0), 2000)
    assert comb.simulate(TRUTH, np.random.default_rng(0)).shape == (11, 11)
    model = comb.covariance(TRUTH)
    assert _relative(data.mean(axis=0), model).max() < 4e-3
    variance = np.mean(_relative(data, model) ** 2, axis=0) * comb.runs
    np.testing.assert_allclose(variance, 1.0, atol=0.15)


def test_fisher_is_the_curvature_of_the_likelihood(full):
    """
    For data equal to the model, -2 ln L grows as d.F.d around the truth:
    ties the information to the misfit, which is coded separately.
    """

    data, information = full.covariance(TRUTH), full.fisher(TRUTH)
    for direction in ([0.01, 0.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0],
                      [0.0, 0.0, 0.2, 0.0], [0.0, 0.0, 0.0, 0.01],
                      [0.01, -0.2, 0.2, 0.01]):
        d = 0.1 * np.array(direction)
        grown = 0.5 * (full.misfit(data, full.covariance(TRUTH + d))
                       + full.misfit(data, full.covariance(TRUTH - d)))
        assert grown == pytest.approx(d @ information @ d, rel=0.02)


def test_error_bounds(comb, full):
    """
    The throat of a pocket of 40 xi from 1000 runs: 0.56 xi from the
    centre, 0.16 xi adding three points, errors that fall as 1 / sqrt(N).
    """

    assert comb.throat(TRUTH) == pytest.approx(45.93, abs=0.01)
    assert comb.bounds(TRUTH)[1] == pytest.approx(0.557, abs=0.01)
    assert full.bounds(TRUTH)[1] == pytest.approx(0.159, abs=0.004)
    longer = PocketExperiment(320.0, runs=4000)
    np.testing.assert_allclose(longer.bounds(TRUTH)[0],
                               0.5 * comb.bounds(TRUTH)[0], rtol=1e-9)


def test_covariance_is_smooth_in_the_radius(full):
    """
    The number of reflections kept depends on R~; it must not jump, or
    the derivatives would. R~ = 40 is where 2 T / (4 R~) is an integer.
    """

    centre = full.covariance(TRUTH)
    step = np.array([0.0, 1.0e-3, 0.0, 0.0])
    ahead = full.covariance(TRUTH + step) - centre
    behind = centre - full.covariance(TRUTH - step)
    assert np.abs(ahead - behind).max() < 0.01 * np.abs(ahead).max()


def test_fit_recovers_the_pocket_without_noise(comb, starts):
    found = comb.fit(comb.covariance(TRUTH), starts)
    np.testing.assert_allclose(found.parameters, TRUTH, atol=2e-3)
    assert found.misfit < 1e-4
    assert found.throat == pytest.approx(comb.throat(TRUTH), abs=2e-3)


def test_fit_scatters_as_the_fisher_information_says(full):
    """d.F.d is a chi-squared with 4 degrees of freedom: mean 4."""

    information = full.fisher(TRUTH)
    start = full.scan([TRUTH[:3] + [0.002, 0.1, -0.2]])
    distances = []
    for data in full.simulate(TRUTH, np.random.default_rng(5), 12):
        found = full.fit(data, start)
        d = found.parameters - TRUTH
        distances.append(d @ information @ d)
    # mean of 12: standard deviation 0.8
    assert np.mean(distances) == pytest.approx(4.0, abs=2.5)


def test_spectra_tell_distant_shapes_of_the_edge_only(full):
    """
    Data from a cubic edge: an edge of order 4 fits them about as well,
    with the throat right to one standard error; one of order 10 does not.
    """

    data = full.covariance(TRUTH)
    near = PocketExperiment(320.0, radii=RADII, order=4)
    found = near.fit(data, near.scan([(1.997, 40.7, 5.8)]))
    assert 2.0 < found.misfit < 10.0
    assert found.throat == pytest.approx(full.throat(TRUTH), abs=0.25)
    far = PocketExperiment(320.0, radii=RADII, order=10)
    found = far.fit(data, far.scan([(1.985, 42.1, 4.9)]))
    assert found.misfit > 40.0


def test_wrong_requests_are_rejected(comb):
    with pytest.raises(ValueError):
        PocketExperiment(-1.0)
    with pytest.raises(ValueError):
        PocketExperiment(320.0, comb=False)
    with pytest.raises(ValueError):
        PocketExperiment(20.0, band=(0.03, 0.25))
    with pytest.raises(ValueError):
        comb.fit(np.ones(3), [])
    with pytest.raises(ValueError):
        PocketExperiment(320.0, runs=5).simulate(TRUTH,
                                                 np.random.default_rng(0))
