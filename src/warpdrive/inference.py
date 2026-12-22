# ==========================================================
# What a measured spectrum says about an acoustic pocket
#
# The inverse of acoustic.py: given noisy phonon spectra, recover the
# speed of sound inside, the radius of the pocket, the width of its edge
# and, from them, the throat. The likelihood of an averaged periodogram
# is known and the parameters are few, so the tools are the Fisher
# information, which bounds the error of any unbiased method, and a
# weighted least-squares fit, which reaches it.
#
# Author: Lorenzo Monti
# ==========================================================


# --- Standard library imports ---
from dataclasses import dataclass

# --- Third-party imports ---
import numpy as np

# --- Local imports ---
from .acoustic import BogoliubovPocket
from .constants import C_LIGHT
from .metrics.broeck import BroeckMetric


# Finite-difference steps for B, R~, D~ and ln(amplitude)
STEPS = np.array([1.0e-3, 1.0e-2, 1.0e-2, 1.0e-3])


@dataclass
class PocketFit:
    """
    Result of `PocketExperiment.fit`.

    parameters : B, R~, D~, ln(amplitude) at the minimum
    misfit     : 2 (ln L_max - ln L), L_max for a model equal to the data;
                 a chi-squared with (data - 4) degrees of freedom for many
                 runs and a correct model
    throat     : areal radius of the throat, or None without one
    """

    parameters: np.ndarray
    misfit: float
    throat: float


class PocketExperiment:
    """
    Spectra of the phonons in a pocket, averaged over many runs.

    Units are the healing length and the speed of sound outside. The
    parameters are theta = (B, R~, D~, ln a): slowness and radius of the
    pocket, thickness of its edge, and the unknown intensity a of the
    source. The data are, at the frequencies 2 pi k / T that a record of
    duration T resolves,

    - the comb: the s-wave spectrum at the centre;
    - the edge: the intensity at each of `radii`, a time T after the
      source is switched on.

    A periodogram averaged over N runs has a Gamma distribution of shape
    N around its mean S, whatever S is, so

        -ln L = N sum_j [ln S_j + y_j / S_j] + const,
        F_ab  = N sum_j (d ln S_j / d theta_a) (d ln S_j / d theta_b).

    Parameters
    ----------
    duration : T, length of a record [xi_out / c_out]
    radii    : distances from the centre of the edge spectra [xi_out];
               none for the comb alone
    runs     : N
    noise    : detection noise, a constant added to every spectrum in
               units of the incident intensity
    order    : order of the polynomial edge assumed by the model
    nu       : density law assumed by the model, n ~ c_s^(2 nu)
    band     : range of frequencies used
    comb     : False to leave the comb out
    """

    def __init__(self, duration, radii=(), runs=1000, noise=0.1, order=3,
                 nu=1.0, band=(0.03, 0.25), comb=True, n_steps=150):
        if duration <= 0.0 or runs <= 0 or noise < 0.0:
            raise ValueError("need a positive duration and number of runs, "
                             "and a noise that is not negative")
        self.duration = float(duration)
        self.radii = tuple(float(r) for r in radii)
        self.runs = runs
        self.noise = float(noise)
        self.order = int(order)
        self.nu = float(nu)
        self.comb = bool(comb)
        self.n_steps = int(n_steps)
        spacing = 2.0 * np.pi / self.duration
        self.omegas = spacing * np.arange(np.ceil(band[0] / spacing),
                                          np.floor(band[1] / spacing) + 1)
        if self.omegas.size == 0 or not (self.comb or self.radii):
            raise ValueError("no data: the record resolves no frequency of "
                             "the band, or no spectrum was asked for")
        # fine grid under the comb, for the resolution of the record
        self._grid = np.linspace(0.3 * band[0], band[1] + 0.09, 331)
        kernel = np.sinc((self._grid - self.omegas[:, None])
                         * self.duration / (2.0 * np.pi)) ** 2
        self._kernel = kernel / kernel.sum(axis=1, keepdims=True)

    def metric(self, theta):
        """The pocket (B, R~, D~) as a BroeckMetric, shift wall far off."""

        ratio, inner, thickness = (float(v) for v in theta[:3])
        return BroeckMetric(speed=C_LIGHT, radius=20.0 * (inner + thickness),
                            sigma=10.0, inner_radius=inner,
                            thickness=thickness, alpha=ratio - 1.0,
                            order=self.order)

    def throat(self, theta):
        """Areal radius of the throat, None if the pocket has none."""

        found = self.metric(theta).throat(4001)
        return None if found is None else found[1]

    def spectra(self, theta):
        """Expected data S(theta), noise included."""

        pocket = BogoliubovPocket(self.metric(theta), 1.0, 1.0, self.nu,
                                  self.n_steps)
        parts = []
        if self.comb:
            weight = pocket.interior_weight([0], self._grid)[0]
            # einsum: matmul raises spurious warnings on macOS Accelerate
            parts.append(np.einsum("ij,j->i", self._kernel, weight))
        if self.radii:
            reach = pocket._effective(self.omegas)[0].max() / pocket.c_in
            mmax = int(reach * max(self.radii)) + 12
            tau = pocket.fill_time(np.arange(mmax + 1), self.omegas)
            parts += [pocket.filled_intensity(r, self.omegas, self.duration,
                                              mmax=mmax, tau=tau)
                      for r in self.radii]
        return np.exp(theta[3]) * np.concatenate(parts) + self.noise

    def simulate(self, theta, rng, repeats=None):
        """
        One data set, the spectra averaged over the runs, or an array of
        `repeats` independent ones.
        """

        shape = self._size() if repeats is None else (repeats, self._size())
        return self.spectra(theta) * rng.gamma(self.runs, 1.0 / self.runs,
                                               shape)

    def _size(self):
        return self.omegas.size * (int(self.comb) + len(self.radii))

    def _log_slopes(self, theta):
        """d ln S / d theta, one row per parameter."""

        theta = np.asarray(theta, dtype=float)
        rows = []
        for step in np.diag(STEPS):
            rows.append((np.log(self.spectra(theta + step))
                         - np.log(self.spectra(theta - step)))
                        / (2.0 * step.sum()))
        return np.array(rows)

    def fisher(self, theta):
        """Fisher information of the four parameters."""

        slopes = self._log_slopes(theta)
        return self.runs * np.einsum("ij,kj->ik", slopes, slopes)

    def bounds(self, theta):
        """
        Smallest standard errors an unbiased method can reach: those of
        the four parameters, and that of the throat.
        """

        covariance = np.linalg.inv(self.fisher(theta))
        gradient = np.zeros(4)
        for i, step in enumerate(np.diag(STEPS)[:3]):
            gradient[i] = (self.throat(theta + step)
                           - self.throat(theta - step)) / (2.0 * STEPS[i])
        return (np.sqrt(np.diag(covariance)),
                float(np.sqrt(gradient @ covariance @ gradient)))

    def misfit(self, data, model):
        """2 N sum [y/S - 1 - ln(y/S)]: 0 for a perfect model."""

        ratio = np.asarray(data) / model
        return float(2.0 * self.runs
                     * np.sum(ratio - 1.0 - np.log(ratio), axis=-1))

    def fit(self, data, starts, n_best=3, iterations=25):
        """
        Maximum likelihood by weighted least squares (Levenberg-Marquardt
        on the Fisher information).

        The misfit has several minima, one per way of matching the
        resonances, so a single start is not safe: the fit runs from the
        `n_best` best of `starts`, the output of `scan` on a grid of
        pockets, which many data sets can share, and keeps the lowest.
        """

        data = np.asarray(data, dtype=float)
        if data.shape != (self._size(),):
            raise ValueError(f"expected {self._size()} data, "
                             f"got shape {data.shape}")
        ranked = sorted(((self.misfit(data, model), i)
                         for i, (_, model) in enumerate(starts)))
        best = None
        for _, i in ranked[:n_best]:
            found = self._descend(data, starts[i][0], iterations)
            if best is None or found[1] < best[1]:
                best = found
        return PocketFit(best[0], best[1], self.throat(best[0]))

    def scan(self, points):
        """[(theta, spectra)] at the given (B, R~, D~), to start fits."""

        points = np.asarray(points, dtype=float)
        return [(np.append(p, 0.0), self.spectra(np.append(p, 0.0)))
                for p in points]

    def _descend(self, data, theta, iterations):
        theta = np.array(theta, dtype=float)
        model = self.spectra(theta)
        cost, damping = self.misfit(data, model), 1.0e-2
        lowest = np.maximum(0.5 * theta[:3], [1.05, 5.0, 0.3])
        highest = np.maximum(2.0 * theta[:3], [0.0, 0.0, 10.0])
        for _ in range(iterations):
            slopes = self._log_slopes(theta)
            normal = np.einsum("ij,kj->ik", slopes, slopes)
            force = np.einsum("ij,j->i", slopes, data / model - 1.0)
            for _ in range(8):
                step = np.linalg.solve(
                    normal + damping * np.diag(np.diag(normal)), force)
                trial = theta + step
                # stay near the start: B > 1, lengths the solver resolves
                trial[:3] = np.clip(trial[:3], lowest, highest)
                proposed = self.spectra(trial)
                new = self.misfit(data, proposed)
                if new < cost:
                    break
                damping *= 5.0
            else:
                break
            gain, theta, model, cost = cost - new, trial, proposed, new
            damping *= 0.2
            if gain < 1.0e-6 * (1.0 + cost):
                break
        return theta, cost
