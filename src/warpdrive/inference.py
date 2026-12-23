# ==========================================================
# What a measured spectrum says about an acoustic pocket
#
# The inverse of acoustic.py: given noisy phonon spectra, recover the
# speed of sound inside, the radius of the pocket, the width of its edge
# and, from them, the throat. The data are the cross-spectra of one
# record, which starts when the source is switched on, at a few points of
# the pocket. Their likelihood is known and the parameters are few, so
# the tools are the Fisher information, which bounds the error of any
# unbiased method, and a maximum-likelihood fit, which reaches it.
#
# Author: Lorenzo Monti
# ==========================================================


# --- Standard library imports ---
from dataclasses import dataclass

# --- Third-party imports ---
import numpy as np

# --- Local imports ---
from .acoustic import BogoliubovPocket, cylindrical_riccati
from .constants import C_LIGHT
from .metrics.broeck import BroeckMetric


# Finite-difference steps for B, R~, D~ and ln(amplitude)
STEPS = np.array([1.0e-3, 1.0e-2, 1.0e-2, 1.0e-3])


def _dagger(matrix):
    return np.conj(np.swapaxes(matrix, -1, -2))


def _product(a, b):
    # NumPy 2 on macOS Accelerate flags spurious floating-point errors in
    # matmul even for finite inputs
    with np.errstate(all="ignore"):
        return a @ b


@dataclass
class PocketFit:
    """
    Result of `PocketExperiment.fit`.

    parameters : B, R~, D~, ln(amplitude) at the minimum
    misfit     : 2 (ln L_max - ln L), L_max for a model equal to the data;
                 a chi-squared with Q^2 - 4 degrees of freedom, Q the size
                 of the data matrix, for many runs and a correct model
    throat     : areal radius of the throat, or None without one
    """

    parameters: np.ndarray
    misfit: float
    throat: float


class PocketExperiment:
    """
    Phonons recorded at a few points of a pocket, over many runs.

    Units are the healing length and the speed of sound outside. The
    parameters are theta = (B, R~, D~, ln a): slowness and radius of the
    pocket, thickness of its edge, and the unknown intensity a of the
    source. An incoherent isotropic flux is switched on, its front reaches
    the pocket at t = 0, and the field is recorded from 0 to T at the
    centre and at the distances `radii`, along one direction. The data are
    the Fourier amplitudes of each record at the frequencies 2 pi k / T it
    resolves, multiplied in pairs and averaged over the runs: a Hermitian
    matrix Y, whose diagonal holds the spectra.

    With g_m(rho, t) the response of the partial wave m to a pulse and

        H_t(rho, w) = int_0^t g_m(rho, t') exp(i w t') dt',

    the wave that entered at T - t has contributed H_t, so the expected
    matrix is, with p and q running over points and frequencies,

        C_pq = a sum_m eps_m (1 / T) int_0^T H_t(p) H_t(q)*
                     exp(-i (w_p - w_q) t) dt  +  noise delta_pq.

    It holds the comb, the slow filling of the edge, and the correlations
    between points, which see the same waves, and between frequencies.
    The amplitudes are Gaussian, so Y over N runs follows a complex
    Wishart distribution:

        -ln L = N [ln det C + tr(C^-1 Y)] + const,
        F_ab  = N tr(C^-1 dC/da C^-1 dC/db).

    Parameters
    ----------
    duration : T, length of a record [xi_out / c_out], at least about one
               round trip of the pocket
    radii    : distances from the centre of the points near the edge
               [xi_out]; none for the centre alone
    runs     : N
    noise    : detection noise, white and independent at each point, in
               units of the incident intensity
    order    : order of the polynomial edge assumed by the model
    nu       : density law assumed by the model, n ~ c_s^(2 nu)
    band     : range of frequencies used
    comb     : False to leave the centre out
    """

    def __init__(self, duration, radii=(), runs=1000, noise=0.1, order=3,
                 nu=1.0, band=(0.03, 0.25), comb=True, n_steps=150):
        if duration <= 0.0 or runs <= 0 or noise <= 0.0:
            raise ValueError("need a positive duration, number of runs "
                             "and noise")
        self.duration = float(duration)
        self.radii = tuple(float(r) for r in radii)
        self.points = ((0.0,) if comb else ()) + self.radii
        self.runs = int(runs)
        self.noise = float(noise)
        self.order = int(order)
        self.nu = float(nu)
        self.n_steps = int(n_steps)
        spacing = 2.0 * np.pi / self.duration
        self.omegas = spacing * np.arange(np.ceil(band[0] / spacing),
                                          np.floor(band[1] / spacing) + 1)
        if self.omegas.size == 0 or not self.points:
            raise ValueError("no data: the record resolves no frequency of "
                             "the band, or no point was asked for")
        self.size = self.omegas.size * len(self.points)

        # frequencies behind the response: spacing 2 pi / 4T, so that it
        # repeats only after 4T, and a source that fades out off the band
        self._top = band[1] + 0.02
        end = band[1] + 0.11
        step = 0.25 * spacing
        self._w = w = step * np.arange(1, int(end / step) + 1)
        rise = np.clip(w / self.omegas[0], 0.0, 1.0)
        fall = np.clip((end - w) / 0.1, 0.0, 1.0)
        self._source = (np.sin(0.5 * np.pi * rise)
                        * np.sin(0.5 * np.pi * fall)) ** 2
        # times, starting a little early: fading the source smears the
        # arrival of the front
        n = int(np.ceil(self.duration / 3.0))
        dt = self.duration / n
        self._early = int(round(60.0 / dt))
        times = dt * (np.arange(n + self._early) + 0.5 - self._early)
        self._to_time = np.exp(-1j * np.outer(w, times)) * step / (2 * np.pi)
        self._to_omega = np.exp(1j * np.outer(self.omegas, times)) * dt
        self._advance = np.conj(self._to_omega[:, self._early:]) / dt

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

    def _response(self, theta):
        """
        sqrt(eps_m) g_m(rho, t), shape (points, modes, times): the Fourier
        transform of the amplitude inside, summed over the reflections off
        the edge. A closed sum would need a grid as fine as the narrowest
        resonance; two records' worth of round trips are enough for what
        happens within one.
        """

        pocket = BogoliubovPocket(self.metric(theta), 1.0, 1.0, self.nu,
                                  self.n_steps)
        w = self._w
        inside, outside = pocket._effective(w)
        k = inside / pocket.c_in
        reach = k[w < self._top].max() * max(self.points)
        ms = np.arange(int(reach) + 9 if reach > 0.0 else 1)
        incoming, outgoing = pocket.crossing(ms, w)
        # the last trip fades in: an integer number would jump with R~
        trips = 1.0 + 2.0 * self.duration / (4.0 * pocket.inner)
        with np.errstate(all="ignore"):
            back = -np.conj(outgoing) / incoming
            wave = np.sqrt(pocket._flux_ratio(w)) / incoming
            total = np.zeros_like(wave)
            for i in range(int(np.ceil(trips))):
                total += min(1.0, trips - i) * wave
                wave = wave * back
        total = np.where(np.isfinite(total), total, 0.0)
        total *= self._source * np.exp(1j * outside * pocket.outer)
        shapes = []
        for rho in self.points:
            if rho == 0.0:
                shapes.append(np.where(ms == 0, 1.0, 0.0)[:, None]
                              * np.ones(w.size))
            else:
                x = k * rho
                shapes.append(cylindrical_riccati(int(ms[-1]), x)[0]
                              / np.sqrt(0.5 * np.pi * x))
        eps = np.where(ms == 0, 1.0, 2.0)[:, None]
        return _product(np.array(shapes) * np.sqrt(eps) * total,
                        self._to_time)

    def covariance(self, theta):
        """Expected data matrix C(theta), points first, then frequencies."""

        g = self._response(theta)
        partial = np.cumsum(g[:, None] * self._to_omega[:, None], axis=-1)
        partial = partial[..., self._early:] * self._advance[:, None]
        flat = partial.reshape(self.size, -1)
        return (np.exp(theta[3]) * _product(flat, _dagger(flat))
                / partial.shape[-1]
                + self.noise * np.eye(self.size))

    def spectra(self, theta):
        """Expected spectra, noise included: one row per point."""

        return np.diag(self.covariance(theta)).real.reshape(
            len(self.points), -1)

    def simulate(self, theta, rng, repeats=None):
        """
        One data matrix, averaged over the runs, or an array of `repeats`
        independent ones (Bartlett's construction of a Wishart matrix).
        """

        if self.runs < self.size:
            raise ValueError(f"need at least {self.size} runs, as many as "
                             "the data")
        shape = (1 if repeats is None else repeats, self.size, self.size)
        normal = np.tril(rng.normal(size=shape) + 1j * rng.normal(size=shape),
                         -1) / np.sqrt(2.0)
        i = np.arange(self.size)
        normal[:, i, i] = np.sqrt(rng.gamma(self.runs - i, size=shape[:2]))
        root = _product(np.linalg.cholesky(self.covariance(theta)), normal)
        data = _product(root, _dagger(root)) / self.runs
        return data[0] if repeats is None else data

    def _whitened(self, theta, model):
        """W with W C W+ = 1, and W dC/dtheta W+, one row per parameter."""

        theta = np.asarray(theta, dtype=float)
        white = np.linalg.inv(np.linalg.cholesky(model))
        rows = []
        for step in np.diag(STEPS):
            change = ((self.covariance(theta + step)
                       - self.covariance(theta - step)) / (2.0 * step.sum()))
            rows.append(_product(_product(white, change),
                                 _dagger(white)).ravel())
        return white, np.array(rows)

    def fisher(self, theta):
        """Fisher information of the four parameters."""

        _, rows = self._whitened(theta, self.covariance(theta))
        return self.runs * np.einsum("ij,kj->ik", rows, rows.conj()).real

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
        """2 N [tr(C^-1 Y) - Q - ln det(C^-1 Y)]: 0 for a perfect model."""

        ratio = np.linalg.solve(model, data)
        with np.errstate(all="ignore"):         # as in _product
            logdet = np.linalg.slogdet(ratio)[1]
        return float(2.0 * self.runs * (np.trace(ratio).real - self.size
                                        - logdet))

    def fit(self, data, starts, n_best=3, iterations=25):
        """
        Maximum likelihood by scoring: Levenberg-Marquardt steps on the
        Fisher information.

        The misfit has several minima, one per way of matching the
        resonances, so a single start is not safe: the fit runs from the
        `n_best` best of `starts`, the output of `scan` on a grid of
        pockets, which many data sets can share, and keeps the lowest.
        """

        data = np.asarray(data)
        if data.shape != (self.size, self.size):
            raise ValueError(f"expected a {self.size} x {self.size} matrix, "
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
        """[(theta, covariance)] at the given (B, R~, D~), to start fits."""

        points = np.asarray(points, dtype=float)
        return [(np.append(p, 0.0), self.covariance(np.append(p, 0.0)))
                for p in points]

    def _descend(self, data, theta, iterations):
        theta = np.array(theta, dtype=float)
        model = self.covariance(theta)
        cost, damping = self.misfit(data, model), 1.0e-2
        lowest = np.maximum(0.5 * theta[:3], [1.05, 5.0, 0.3])
        highest = np.maximum(2.0 * theta[:3], [0.0, 0.0, 10.0])
        for _ in range(iterations):
            white, rows = self._whitened(theta, model)
            normal = np.einsum("ij,kj->ik", rows, rows.conj()).real
            excess = _product(_product(white, data - model), _dagger(white))
            force = np.einsum("ij,j->i", rows.conj(), excess.ravel()).real
            for _ in range(8):
                step = np.linalg.solve(
                    normal + damping * np.diag(np.diag(normal)), force)
                trial = theta + step
                # stay near the start: B > 1, lengths the solver resolves
                trial[:3] = np.clip(trial[:3], lowest, highest)
                proposed = self.covariance(trial)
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
