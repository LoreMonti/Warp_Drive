# ==========================================================
# Tests for the inference of an acoustic pocket from its spectra
#
# The forward model is tested in test_acoustic.py. These pin the
# statistics: the Fisher information against the curvature of the
# likelihood itself, the noise law, and a fit that recovers a pocket
# and scatters as the bound says. The last ones pin the limit of the
# method: spectra do not tell one shape of the edge from another.
#
# Author: Lorenzo Monti
# ==========================================================

import itertools

import numpy as np
import pytest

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


def test_a_record_resolves_multiples_of_its_inverse(comb, full):
    """2 pi / T apart, all inside the band; one spectrum per radius."""

    np.testing.assert_allclose(np.diff(comb.omegas), 2.0 * np.pi / 320.0)
    assert comb.omegas[0] >= 0.03 and comb.omegas[-1] <= 0.25
    assert full.spectra(TRUTH).size == 4 * comb.omegas.size
    np.testing.assert_allclose(full.spectra(TRUTH)[:comb.omegas.size],
                               comb.spectra(TRUTH))


def test_amplitude_scales_the_signal_and_not_the_noise(comb):
    louder = TRUTH + [0.0, 0.0, 0.0, np.log(3.0)]
    np.testing.assert_allclose(comb.spectra(louder) - comb.noise,
                               3.0 * (comb.spectra(TRUTH) - comb.noise))


def test_simulated_spectra_scatter_as_averaged_periodograms(comb):
    """Mean S and relative variance 1 / N."""

    rng = np.random.default_rng(0)
    seen = comb.simulate(TRUTH, rng, 400)
    assert comb.simulate(TRUTH, rng).shape == seen.shape[1:]
    ratio = seen / comb.spectra(TRUTH)
    assert ratio.mean() == pytest.approx(1.0, abs=2e-3)
    assert ratio.var() == pytest.approx(1.0 / comb.runs, rel=0.1)


def test_fisher_is_the_curvature_of_the_likelihood(full):
    """
    For data equal to the model, -2 ln L grows as d.F.d around the truth:
    ties the information to the misfit, which is coded separately.
    """

    data, information = full.spectra(TRUTH), full.fisher(TRUTH)
    for direction in ([0.01, 0.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0],
                      [0.0, 0.0, 0.2, 0.0], [0.0, 0.0, 0.0, 0.01],
                      [0.01, -0.2, 0.2, 0.01]):
        d = 0.2 * np.array(direction)
        grown = 0.5 * (full.misfit(data, full.spectra(TRUTH + d))
                       + full.misfit(data, full.spectra(TRUTH - d)))
        assert grown == pytest.approx(d @ information @ d, rel=0.02)


def test_error_bounds(comb, full):
    """
    The throat of a pocket of 40 xi from 1000 runs: 0.55 xi from the comb,
    0.41 xi adding the edge, and errors that fall as 1 / sqrt(N).
    """

    assert comb.throat(TRUTH) == pytest.approx(45.93, abs=0.01)
    assert comb.bounds(TRUTH)[1] == pytest.approx(0.55, abs=0.01)
    assert full.bounds(TRUTH)[1] == pytest.approx(0.41, abs=0.01)
    longer = PocketExperiment(320.0, runs=4000)
    np.testing.assert_allclose(longer.bounds(TRUTH)[0],
                               0.5 * comb.bounds(TRUTH)[0], rtol=1e-9)


def test_fit_recovers_the_pocket_without_noise(comb, starts):
    found = comb.fit(comb.spectra(TRUTH), starts)
    np.testing.assert_allclose(found.parameters, TRUTH, atol=1e-3)
    assert found.misfit < 1e-6
    assert found.throat == pytest.approx(comb.throat(TRUTH), abs=1e-3)


def test_fit_scatters_as_the_fisher_information_says(comb, starts):
    """d.F.d is a chi-squared with 4 degrees of freedom: mean 4, and the
    misfit one with 11 - 4 = 7."""

    precise = PocketExperiment(320.0, runs=100000)
    information = precise.fisher(TRUTH)
    rng = np.random.default_rng(5)
    distances, misfits = [], []
    for data in precise.simulate(TRUTH, rng, 12):
        found = precise.fit(data, starts, n_best=1)
        d = found.parameters - TRUTH
        distances.append(d @ information @ d)
        misfits.append(found.misfit)
    # means of 12: standard deviations 0.8 and 1.1
    assert np.mean(distances) == pytest.approx(4.0, abs=2.5)
    assert np.mean(misfits) == pytest.approx(7.0, abs=3.3)


def test_spectra_do_not_tell_the_shape_of_the_edge(full):
    """
    Data from an edge of order 10, fitted as a cubic: a perfect fit, with
    the width right and the throat wrong by several standard errors.
    """

    other = PocketExperiment(320.0, radii=RADII, order=10)
    truth = np.array([2.0, 40.0, 12.93, 0.0])
    found = full.fit(other.spectra(truth), full.scan([(2.0, 39.5, 5.6)]))
    assert found.misfit < 1.0
    assert other.throat(truth) - found.throat == pytest.approx(1.8, abs=0.1)
    assert full.bounds(found.parameters)[1] < 0.35


def test_wrong_requests_are_rejected(comb):
    with pytest.raises(ValueError):
        PocketExperiment(-1.0)
    with pytest.raises(ValueError):
        PocketExperiment(320.0, comb=False)
    with pytest.raises(ValueError):
        PocketExperiment(20.0, band=(0.03, 0.25))
    with pytest.raises(ValueError):
        comb.fit(np.ones(3), [])
