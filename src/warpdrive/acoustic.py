# ==========================================================
# Phonons in a two-dimensional condensate at rest
#
# Low-energy phonons of a Bose-Einstein condensate with density n(r) and
# speed of sound c_s(r) see, in 2+1 dimensions, the acoustic metric
#
#     ds^2 = (n / c_s)^2 [ -c_s^2 dt^2 + dr^2 + r^2 dphi^2 ].
#
# Rays ignore the conformal factor and follow the geodesics of the
# optical metric dsigma^2 = (dr^2 + r^2 dphi^2) / c_s^2, whose length is
# the travel time. Waves do not: a minimally coupled scalar is conformally
# invariant only in 1+1, and in 2+1 the factor n / c_s enters the wave
# equation.
#
# This is the tool section 5 needs for an acoustic pocket. It is first
# checked on a published experiment: Viermann et al., Nature 611, 260
# (2022), where a harmonically trapped 2D condensate approximates a
# space of negative curvature.
#
# Author: Lorenzo Monti
# ==========================================================


# --- Standard library imports ---
import math

# --- Third-party imports ---
import numpy as np

# --- Local imports ---
from .integrators import integrate_adaptive


class ThomasFermiDisc:
    """
    A two-dimensional condensate in a harmonic trap, in the Thomas-Fermi
    limit: n = n_0 (1 - r^2/R^2) and, since c_s^2 = g n / m,

        c_s(r) = c_0 sqrt(1 - r^2 / R^2),   r < R.

    Its optical metric has Gaussian curvature

        K(r) = c_s^2 lap(ln c_s) = -2 c_0^2 / (R^2 - r^2)   [s^-2],

    negative everywhere, -2 c_0^2 / R^2 at the centre and diverging at
    the edge: a space of constant negative curvature only near the
    centre, which is the sense in which Viermann et al. call it
    hyperbolic.

    Parameters
    ----------
    sound_speed : c_0, speed of sound at the centre [m s^-1]
    radius      : Thomas-Fermi radius R [m]
    density     : n_0, areal density at the centre [m^-2]
    """

    def __init__(self, sound_speed, radius, density=1.0):
        if sound_speed <= 0.0 or radius <= 0.0:
            raise ValueError("need a positive speed of sound and radius")
        self.sound_speed = float(sound_speed)
        self.radius = float(radius)
        self.density = float(density)

    @classmethod
    def from_viermann_2022(cls):
        """
        The potassium-39 condensate of Viermann et al. (2022): speed of
        sound 1.2 um/ms at the centre, Thomas-Fermi radius 25 um, central
        density 1.3e9 cm^-2.
        """

        return cls(sound_speed=1.2e-3, radius=25.0e-6, density=1.3e13)

    # --- Profiles ---
    def speed(self, r):
        """c_s(r) [m s^-1], zero at and beyond the edge."""

        u = 1.0 - (np.asarray(r, dtype=float) / self.radius) ** 2
        return self.sound_speed * np.sqrt(np.clip(u, 0.0, None))

    def speed_derivative(self, r):
        """dc_s/dr [s^-1], for r < R."""

        r = np.asarray(r, dtype=float)
        return -self.sound_speed ** 2 * r / (self.radius ** 2
                                             * self.speed(r))

    def number_density(self, r):
        """n(r) = n_0 (1 - r^2/R^2) [m^-2]."""

        u = 1.0 - (np.asarray(r, dtype=float) / self.radius) ** 2
        return self.density * np.clip(u, 0.0, None)

    def conformal_factor(self, r):
        """
        n / c_s, the factor whose square multiplies the 2+1 acoustic
        metric. Rays do not see it; waves do. For a Thomas-Fermi disc it
        is (n_0 / c_0) sqrt(1 - r^2/R^2). [s m^-3]
        """

        return self.number_density(r) / self.speed(r)

    def gaussian_curvature(self, r):
        """K(r) = -2 c_0^2 / (R^2 - r^2) of the optical metric [s^-2]."""

        r = np.asarray(r, dtype=float)
        return -2.0 * self.sound_speed ** 2 / (self.radius ** 2 - r ** 2)

    # --- Rays ---
    def radial_travel_time(self, start, end):
        """
        Time for a ray to run radially from r = start to r = end, the
        length of the optical metric along the radius,

            t = (R / c_0) [arcsin(start / R) - arcsin(end / R)]   [s].
        """

        R = self.radius
        return R / self.sound_speed * (math.asin(start / R)
                                       - math.asin(end / R))

    def trace_rays(self, positions, directions, duration, rtol=1.0e-10):
        """
        Phonon rays from the eikonal Hamiltonian w = c_s(r) |p|, in lab
        time t:

            dx/dt = c_s p / |p|,   dp/dt = -|p| grad c_s.

        w and the angular momentum x p_y - y p_x are conserved, so every
        ray is a geodesic of the optical metric.

        positions  : (n, 2) starting points [m]
        directions : (n, 2) starting directions, any length
        duration   : integration time [s]
        Returns the final (n, 2) positions and (n, 2) momenta, with |p| = 1
        initially.
        """

        positions = np.atleast_2d(np.asarray(positions, dtype=float))
        directions = np.atleast_2d(np.asarray(directions, dtype=float))
        momenta = directions / np.linalg.norm(directions, axis=1)[:, None]
        state0 = np.vstack([positions.T, momenta.T])

        def rhs(t, state, members):
            x, y, px, py = state
            r = np.hypot(x, y)
            safe = np.where(r > 0.0, r, 1.0)
            c = self.speed(r)
            dc = np.where(r > 0.0, self.speed_derivative(r), 0.0)
            norm = np.hypot(px, py)
            return np.array([c * px / norm, c * py / norm,
                             -norm * dc * x / safe, -norm * dc * y / safe])

        _, state, _ = integrate_adaptive(rhs, state0, duration, rtol=rtol,
                                         atol=1.0e-14 * self.radius,
                                         first_step=duration * 1.0e-4)
        return state[:2].T, state[2:].T


# --- Waves: the acoustic pocket as a cavity ---
def cylindrical_riccati(mmax, x):
    """
    hat j_m(x) = sqrt(pi x / 2) J_m(x) and hat y_m(x) = sqrt(pi x / 2)
    Y_m(x), with their x-derivatives, for m = 0 .. mmax and x > 0: the
    free radial solutions u of a 2D wave in the Liouville form, with
    Wronskian hat j hat y' - hat y hat j' = 1.

    J_m by downward recurrence normalised with J_0 + 2 sum J_2k = 1
    (Miller), Y_m upward from Y_0 and Y_1, stable for both. These two come
    from Neumann's series over the same J_m,

        Y_0 = (2 / pi) (ln(x/2) + gamma) J_0
              - (4 / pi) sum_k (-1)^k J_2k / k,

    and Y_1 = -Y_0'.

    Returns (j, y, dj, dy), each of shape (mmax + 1,) + x.shape.
    """

    x = np.asarray(x, dtype=float)
    if np.any(x <= 0.0):
        raise ValueError("Bessel functions here need x > 0")
    flat = x.ravel()

    start = 2 * ((mmax + int(np.max(flat)) + 40) // 2) + 2
    J = np.zeros((max(mmax, 1) + 1, flat.size))
    norm, even, odd = np.zeros((3, flat.size))
    above, current = np.zeros(flat.size), np.full(flat.size, 1.0e-300)
    for m in range(start, 0, -1):
        above, current = current, 2.0 * m / flat * current - above
        index = m - 1
        if index < len(J):
            J[index] = current
        k = (index + 1) // 2
        sign = -1.0 if k % 2 else 1.0
        if index % 2:
            odd += sign * current * (0.5 / k + (0.5 / (k - 1) if k > 1
                                                else 0.0))
        elif index > 0:
            even += sign * current / k
        norm += current * (2.0 if index % 2 == 0 and index > 0 else
                           1.0 if index == 0 else 0.0)
        big = np.abs(current) > 1.0e250
        if np.any(big):
            J[:, big] *= 1.0e-250
            norm[big] *= 1.0e-250
            even[big] *= 1.0e-250
            odd[big] *= 1.0e-250
            above[big] *= 1.0e-250
            current[big] *= 1.0e-250
    J /= norm
    logarithm = np.log(0.5 * flat) + np.euler_gamma

    Y = np.empty((max(mmax, 1) + 1, flat.size))
    Y[0] = 2.0 / np.pi * (logarithm * J[0] - 2.0 * even / norm)
    Y[1] = 2.0 / np.pi * (logarithm * J[1] - J[0] / flat
                          + 2.0 * odd / norm)
    with np.errstate(over="ignore", invalid="ignore"):
        for m in range(1, mmax):
            Y[m + 1] = 2.0 * m / flat * Y[m] - Y[m - 1]

    # Z_m' = Z_{m-1} - (m/x) Z_m, with Z_{-1} = -Z_1
    ms = np.arange(mmax + 1)[:, None]
    Jlow = np.vstack([-J[1:2], J[:-1]])[:mmax + 1]
    Ylow = np.vstack([-Y[1:2], Y[:-1]])[:mmax + 1]
    J, Y = J[:mmax + 1], Y[:mmax + 1]
    with np.errstate(over="ignore", invalid="ignore"):
        dJ = Jlow - ms / flat * J
        dY = Ylow - ms / flat * Y
        scale = np.sqrt(0.5 * np.pi * flat)
        dscale = 0.5 * scale / flat
        out = (scale * J, scale * Y, dscale * J + scale * dJ,
               dscale * Y + scale * dY)
    shape = (mmax + 1,) + x.shape
    return tuple(f.reshape(shape) for f in out)


class AcousticPocket:
    """
    An acoustic Van Den Broeck pocket in a 2D condensate at rest: the
    speed of sound follows the conformal factor of section 1,

        c_s(r) = c_out / B(r),   B = 1 + alpha inside r < R~, 1 beyond
        R~ + D~, Van Den Broeck's polynomial in between,

    so the optical areal radius A = r / c_s = B r / c_out is the areal
    radius of section 3 in units of time, and rays coincide with light
    rays. The density is n proportional to B^(-2 nu): nu = 1 for a
    uniform coupling (c_s^2 = g n / m, slow sound from low density),
    nu = 0 for uniform density and a coupling tuned in space.

    For phi = exp(-i w t) exp(i m varphi) R(r), with optical distance
    ds = dr / c_s and R = u / sqrt(q), q = r n / c_s = A n,

        u'' + [w^2 - m^2 / A^2 - (sqrt q)'' / sqrt q] u = 0,

    primes in s. The density enters through q: the conformal factor
    n / c_s of the 2+1 acoustic metric, which does not drop out of the
    wave equation of a minimally coupled scalar (it does only in 1+1).

    Parameters
    ----------
    metric  : BroeckMetric giving R~, D~, alpha and the order n of B
    c_out   : speed of sound outside the pocket [m s^-1]
    nu      : density exponent, 1 (uniform coupling) or 0 (uniform density)
    n_steps : RK4 steps across the transition
    healing : healing length xi_out = hbar / m c_out outside [m]; if given,
              the Bogoliubov dispersion is included in the local-index
              approximation (see `bogoliubov_wavenumber`), with
              xi = xi_out B inside, since xi scales as 1 / c_s
    """

    def __init__(self, metric, c_out, nu=1.0, n_steps=4000, healing=None):
        self.metric = metric
        self.healing = None if healing is None else float(healing)
        self.c_out = float(c_out)
        self.nu = float(nu)
        self.n_steps = int(n_steps)
        self.inner = metric.inner_radius
        self.outer = metric.inner_radius + metric.thickness
        self.c_in = self.c_out / (1.0 + metric.alpha)

        h = metric.thickness / self.n_steps
        r = self.inner + 0.5 * h * np.arange(2 * self.n_steps + 1)
        # B'' jumps at R~: take the limit from the transition side
        r[0] += 1.0e-9 * h
        _, B, B1, B2 = metric._profiles(r)
        c = self.c_out / B
        a, b = B1 / B, B2 / B
        # log-derivatives of c and n, from c = c_out / B and n ~ B^(-2 nu)
        c_r, c_rr = -a, 2.0 * a ** 2 - b
        n_r = -2.0 * self.nu * a
        n_rr = (2.0 * self.nu * (2.0 * self.nu + 1.0) * a ** 2
                - 2.0 * self.nu * b)
        # lambda = ln sqrt(q) = (ln r + ln n - ln c) / 2
        lam_r = 0.5 * (1.0 / r + n_r - c_r)
        lam_rr = 0.5 * (-1.0 / r ** 2 + n_rr - n_r ** 2 - c_rr + c_r ** 2)
        self._h = h
        self._c = c
        self._xi = None if self.healing is None else self.healing * B
        self._areal = r / c
        self._curvature = c ** 2 * (lam_rr + lam_r ** 2) + c ** 2 * c_r * lam_r

    def bogoliubov_wavenumber(self, omegas, c, xi):
        """
        Wavenumber of a Bogoliubov phonon of frequency w where the speed of
        sound is c and the healing length xi,

            w^2 = c^2 k^2 (1 + k^2 xi^2 / 4)
            =>  k^2 = (2 / xi^2) (sqrt(1 + w^2 xi^2 / c^2) - 1),

        w / c for a long wavelength and sqrt(2 w / c xi) for a short one.
        Without a healing length it is w / c. [m^-1]
        """

        omegas = np.asarray(omegas, dtype=float)
        if xi is None:
            return omegas / c
        # sqrt(1 + x^2) - 1 = x^2 / (sqrt(1 + x^2) + 1), without the
        # cancellation that loses digits for long waves
        x2 = (omegas * xi / c) ** 2
        return np.sqrt(2.0 / xi ** 2 * x2 / (np.sqrt(1.0 + x2) + 1.0))

    def _effective(self, omegas):
        """c k_B inside and outside: the frequency the optical wave
        equation sees, equal to w without dispersion."""

        xi_in = None if self.healing is None else (
            self.healing * (1.0 + self.metric.alpha))
        return (self.c_in * self.bogoliubov_wavenumber(omegas, self.c_in,
                                                       xi_in),
                self.c_out * self.bogoliubov_wavenumber(omegas, self.c_out,
                                                        self.healing))

    def _flux_ratio(self, omegas):
        """Flux of a unit wave inside over that of a unit wave outside."""

        inside, outside = self._effective(omegas)
        return inside / outside

    def sqrt_q(self, r):
        """sqrt(q) up to a constant: q = r n / c_s with n ~ B^(-2 nu)."""

        B = self.metric.conformal_profile(r)
        return np.sqrt(np.asarray(r) * B ** (1.0 - 2.0 * self.nu))

    def throat(self):
        """Optical areal radius A_min = min (B r) / c_out [s]."""

        _, areal = self.metric.throat()
        return areal / self.c_out

    def round_trip(self, ms, omegas):
        """
        Time for mode m to cross the pocket and come back [s]: the energy
        it stores over the flux it carries. With x = k_B R~ and optical
        distance s, by Lommel's integral,

            t = 4 int hat j_m^2 ds
              = (pi x^2 / w) [J_m'(x)^2 + (1 - m^2 / x^2) J_m(x)^2],

        divided by the group velocity over c,
        (1 + k^2 xi^2 / 2) / sqrt(1 + k^2 xi^2 / 4), with dispersion.

        For a ray it is the chord 2 sqrt((R~/c_in)^2 - (m/w)^2), which
        however drops to zero with infinite slope at m = k_B R~: a mode
        grazing the edge would fill at once, and every spectrum would jump
        as a mode crosses that line.
        """

        ms = np.asarray(ms, dtype=int)
        inside, _ = self._effective(omegas)
        inside = np.atleast_1d(np.asarray(inside, dtype=float))
        x = inside * self.inner / self.c_in
        j, _, dj, _ = cylindrical_riccati(int(ms.max()), x)
        # hat j = sqrt(pi x / 2) J: back to J and J'
        scale = np.sqrt(0.5 * np.pi * x)
        bessel = j[ms] / scale
        slope = dj[ms] / scale - 0.5 * bessel / x
        trip = np.pi * x ** 2 / inside * (
            slope ** 2 + (1.0 - (ms[:, None] / x) ** 2) * bessel ** 2)
        if self.healing is None:
            return trip
        k_xi = inside / self.c_in * self.healing * (1.0 + self.metric.alpha)
        group = (1.0 + 0.5 * k_xi ** 2) / np.sqrt(1.0 + 0.25 * k_xi ** 2)
        return trip / group

    def _carry(self, ms, omegas, u, du):
        lam = (np.asarray(ms, dtype=float) ** 2)[:, None]
        omegas = np.asarray(omegas, dtype=float)[None, :]
        h = self._h

        def w2(i):
            # the local-index Bogoliubov frequency, w itself without xi
            if self._xi is None:
                return omegas ** 2
            return (self._c[i] * self.bogoliubov_wavenumber(
                omegas, self._c[i], self._xi[i])) ** 2

        def rhs(i, u, du):
            potential = lam / self._areal[i] ** 2 + self._curvature[i]
            return du / self._c[i], (potential - w2(i)) * u / self._c[i]

        for n in range(self.n_steps):
            i = 2 * n
            a1, b1 = rhs(i, u, du)
            a2, b2 = rhs(i + 1, u + 0.5 * h * a1, du + 0.5 * h * b1)
            a3, b3 = rhs(i + 1, u + 0.5 * h * a2, du + 0.5 * h * b2)
            a4, b4 = rhs(i + 2, u + h * a3, du + h * b3)
            u = u + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
            du = du + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        return u, du

    def transfer(self, ms, omegas):
        """
        Exterior coefficients (a, c) of the interior solutions hat j_m and
        hat y_m of w s, s = r / c_in, written as a hat j_m(w A) +
        c hat y_m(w A) outside. Returns (a_j, c_j, a_y, c_y).
        """

        ms = np.asarray(ms, dtype=int)
        omegas = np.asarray(omegas, dtype=float)
        mmax = int(ms.max())
        inside, outside = self._effective(omegas)
        j, y, dj, dy = cylindrical_riccati(mmax, inside * self.inner
                                           / self.c_in)
        u0 = np.concatenate([j[ms], y[ms]])
        du0 = np.concatenate([inside * dj[ms], inside * dy[ms]])
        with np.errstate(over="ignore", invalid="ignore"):
            u, du = self._carry(np.concatenate([ms, ms]), omegas, u0, du0)
            J, Y, dJ, dY = cylindrical_riccati(mmax, outside * self.outer
                                               / self.c_out)
            J, Y, dJ, dY = (np.concatenate([f[ms], f[ms]])
                            for f in (J, Y, dJ, dY))
            a = u * dY - Y * du / outside
            c = J * du / outside - u * dJ
        n = len(ms)
        return a[:n], c[:n], a[n:], c[n:]

    def interior_weight(self, ms, omegas):
        """1 / (a_j^2 + c_j^2): intensity inside per unit incident one."""

        a, c, _, _ = self.transfer(ms, omegas)
        with np.errstate(over="ignore", invalid="ignore"):
            weight = 1.0 / (a ** 2 + c ** 2)
        return np.nan_to_num(weight, nan=0.0, posinf=0.0)

    def crossing(self, ms, omegas):
        """(I, O) for a wave entering the pocket and never coming back."""

        a_j, c_j, a_y, c_y = self.transfer(ms, omegas)
        alpha, gamma = a_j - 1j * a_y, c_j - 1j * c_y
        return 0.5 * (alpha + 1j * gamma), 0.5 * (alpha - 1j * gamma)

    def transmission(self, ms, omegas):
        """
        Single-pass transmission Gamma_m of the transition region: the
        flux Im(u* u') carried in, K_in, over the flux that came,
        K_out |I|^2, with K = c k_B the effective frequency on each side
        (both w without dispersion).
        """

        incoming, _ = self.crossing(ms, omegas)
        with np.errstate(over="ignore", invalid="ignore"):
            gamma = self._flux_ratio(omegas) / np.abs(incoming) ** 2
        return np.nan_to_num(gamma, nan=0.0, posinf=0.0)

    # --- What an experiment sees ---
    def measured_spectrum(self, omegas, duration, weight=None):
        """
        Interior s-wave intensity at the centre, |H|^2 = 1 / N_0, as a
        record of finite duration T resolves it: smoothed with the
        Fejer kernel sinc^2(w T / 2), the expected periodogram of a
        stationary signal observed for a time T. The comb appears only
        once T exceeds about one round trip, and reaches the
        Fabry-Perot contrast for T much longer than it.

        omegas   : uniform grid [rad s^-1], wide enough for the kernel
        duration : record length T [s]
        weight   : 1 / N_0 on that grid, if already computed
        """

        omegas = np.asarray(omegas, dtype=float)
        if weight is None:
            weight = self.interior_weight([0], omegas)[0]
        kernel = np.sinc((omegas[None, :] - omegas[:, None]) * duration
                         / (2.0 * np.pi)) ** 2
        # NumPy 2 on macOS Accelerate flags spurious floating-point errors
        # in matmul even for finite inputs; the result is checked finite
        with np.errstate(all="ignore"):
            smoothed = kernel @ weight
        return smoothed / kernel.sum(axis=1)

    def _delayed_transmission(self, ms, omegas, step=1.0e-4):
        """
        Gamma_m and the duration of a round trip, the delay
        d(phase) / dw of a wave that crosses the pocket and is thrown back
        by the edge: r = -O* / I from inside, by time reversal of
        `crossing`. Central difference, relative step `step`.
        """

        ms = np.asarray(ms, dtype=int)
        omegas = np.atleast_1d(np.asarray(omegas, dtype=float))
        n = omegas.size
        both = np.concatenate([omegas * (1.0 - step), omegas * (1.0 + step)])
        incoming, outgoing = self.crossing(ms, both)
        with np.errstate(all="ignore"):
            gamma = np.nan_to_num(self._flux_ratio(both)
                                  / np.abs(incoming) ** 2,
                                  nan=0.0, posinf=0.0)
            back = -np.conj(outgoing) / incoming
            delay = (np.angle(back[:, n:] * np.conj(back[:, :n]))
                     / (2.0 * step * omegas))
        return 0.5 * (gamma[:, :n] + gamma[:, n:]), delay

    def fill_time(self, ms, omegas):
        """
        tau_m = t / (-ln(1 - Gamma_m)), as in section 4 [s], with t the
        delay of a full round trip, reflection off the edge included. The
        time spent in the edge is part of it: `round_trip` counts the flat
        pocket only, and is several times too short for the modes that
        turn near R~. Where no delay can be resolved, for modes that
        hardly enter the pocket, `round_trip` is used.
        """

        gamma, delay = self._delayed_transmission(ms, omegas)
        gamma = np.clip(gamma, 0.0, 1.0 - 1.0e-15)
        flat = self.round_trip(ms, omegas)
        delay = np.where(np.isfinite(delay) & (delay > 0.0), delay, flat)
        with np.errstate(divide="ignore"):
            return delay / -np.log1p(-gamma)

    def filled_intensity(self, rho, omegas, t, mmax=None, tau=None):
        """
        Intensity at distance rho from the centre of the pocket, a time t
        after a stationary isotropic flux is switched on outside, relative
        to the flux and averaged over each resonance:

            S = sum_m eps_m J_m(w rho / c_in)^2 (1 - exp(-t / tau_m)),

        eps_0 = 1, eps_m = 2; t may be an array of times, which adds a
        leading axis. It tends to 1 everywhere. With a throat,
        points closer to the edge than A_min c_in stay darker for many
        round trips, while modes with m > w A_min tunnel in; a slow-sound
        cavity without a throat fills them all at once. `tau` may carry
        the filling times of m = 0 .. mmax, if already computed.
        """

        omegas = np.atleast_1d(np.asarray(omegas, dtype=float))
        times = np.asarray(t, dtype=float)
        x = self._effective(omegas)[0] * rho / self.c_in
        if mmax is None:
            mmax = int(np.max(x)) + 20
        ms = np.arange(mmax + 1)
        j, _, _, _ = cylindrical_riccati(mmax, x)
        bessel2 = j ** 2 / (0.5 * np.pi * x)
        eps = np.where(ms == 0, 1.0, 2.0)[:, None]
        if tau is None:
            tau = self.fill_time(ms, omegas)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            filled = -np.expm1(-times[..., None, None] / tau)
        return np.sum(eps * bessel2 * np.nan_to_num(filled, nan=0.0),
                      axis=-2)


def modified_log_derivatives(ms, x):
    """
    x I_m'(x) / I_m(x) and x K_m'(x) / K_m(x), shape (len(ms), len(x)).

    I_{m+1} / I_m from the backward recurrence and K_{m+1} / K_m from the
    forward one, each the stable direction; K_1 / K_0 from the integrals
    of exp(-x cosh t) cosh(m t), on which the trapezoid rule converges
    exponentially.
    """

    ms = np.asarray(ms, dtype=int)
    x = np.asarray(x, dtype=float)
    mmax = int(ms.max())

    start = mmax + 30 + int(8.0 * math.sqrt(float(x.max())))
    ratio = x / (start + 1.0 + np.sqrt((start + 1.0) ** 2 + x ** 2))
    growing = np.empty((mmax + 1, x.size))
    for m in range(start - 1, -1, -1):
        ratio = 1.0 / (2.0 * (m + 1) / x + ratio)
        if m <= mmax:
            growing[m] = m + x * ratio

    t = np.linspace(0.0, np.arccosh(1.0 + 40.0 / float(x.min())), 400)
    kernel = np.exp(-x[:, None] * (np.cosh(t) - 1.0))
    kernel[:, 0] *= 0.5
    ratio = (kernel * np.cosh(t)).sum(axis=1) / kernel.sum(axis=1)
    decaying = np.empty((mmax + 1, x.size))
    for m in range(mmax + 1):
        if m > 0:
            ratio = 1.0 / ratio + 2.0 * m / x
        decaying[m] = m - x * ratio
    return growing[ms], decaying[ms]


class BogoliubovPocket(AcousticPocket):
    """
    The same pocket with the full Bogoliubov-de Gennes equations, which
    are of fourth order: what `healing=` approximates by a local index.

    With the background f = sqrt(n), the perturbation of the condensate
    is split into theta (phase) and sigma (relative density, over two).
    The Gross-Pitaevskii equation of the background removes the trap, and
    in units hbar / m = 1

        -(1 / 2 n) div(n grad theta) = w sigma,
        -(1 / 2 n) div(n grad sigma) + 2 c_s^2 sigma = w theta,

    with no approximation: the quantum pressure of the background is in
    the weights n. Where n and c_s are uniform the solutions are

        k_B^2 = 2 (sqrt(c^4 + w^2) - c^2),  sigma = +(k_B^2 / 2 w) theta,
        kappa^2 = k_B^2 + 4 c^2,            sigma = -(kappa^2 / 2 w) theta,

    the phonon and an evanescent wave that dies within half a healing
    length. theta, sigma and their fluxes n r theta', n r sigma' are
    carried across the transition together, so an edge as sharp as xi is
    treated exactly.

    All the observables of `AcousticPocket` are inherited: only the
    transfer across the edge and the flux carried by a phonon,
    n (1 + (k_B^2 / 2 w)^2), change.

    Parameters
    ----------
    As for `AcousticPocket`, with `healing` compulsory.
    """

    def __init__(self, metric, c_out, healing, nu=1.0, n_steps=2000):
        if healing is None or healing <= 0.0:
            raise ValueError("the Bogoliubov-de Gennes pocket needs a "
                             "positive healing length")
        super().__init__(metric, c_out, nu, n_steps, healing=healing)
        # units of the healing length and speed of sound outside
        r = self.inner + 0.5 * self._h * np.arange(2 * self.n_steps + 1)
        self._r = r / self.healing
        self._speed = self._c / self.c_out
        self._density = self._speed ** (2.0 * self.nu)

    def _wavenumbers(self, omegas):
        """w, and (k_B, c, n) inside and outside, in healing units."""

        w = np.asarray(omegas, dtype=float) * self.healing / self.c_out
        c = self.c_in / self.c_out
        inside, outside = self._effective(omegas)
        return (w, inside * self.healing / self.c_in, c,
                c ** (2.0 * self.nu), outside * self.healing / self.c_out)

    def _flux_ratio(self, omegas):
        w, k_in, _, _, k_out = self._wavenumbers(omegas)
        return (super()._flux_ratio(omegas)
                * (1.0 + (k_in ** 2 / (2.0 * w)) ** 2)
                / (1.0 + (k_out ** 2 / (2.0 * w)) ** 2))

    def _phonons(self, ms, k, w, r, n):
        """(theta, n r theta', sigma, n r sigma') of hat j_m / sqrt(k r)
        and hat y_m / sqrt(k r), the Bessel functions up to a constant."""

        x = k * r
        j, y, dj, dy = (f[ms] for f in cylindrical_riccati(int(ms.max()), x))
        ratio = k ** 2 / (2.0 * w)
        waves = []
        for f, df in ((j, dj), (y, dy)):
            theta = f / np.sqrt(x)
            flux = n * x * (df - f / (2.0 * x)) / np.sqrt(x)
            waves.append(np.stack([theta, flux, ratio * theta,
                                   ratio * flux]))
        return waves

    @staticmethod
    def _evanescent(log_derivative, kappa, w, n):
        ratio = np.broadcast_to(-kappa ** 2 / (2.0 * w),
                                log_derivative.shape)
        flux = n * log_derivative
        return np.stack([np.ones_like(flux), flux, ratio, ratio * flux])

    def _carry_bogoliubov(self, ms, w, waves):
        """
        RK4 for the columns (phonon j, phonon y, evanescent). The last
        one grows as exp(kappa r) and would swamp the others; any multiple
        of it may be removed from them, since its amplitude is free, so
        it is projected out as the integration proceeds.
        """

        square = (np.asarray(ms, dtype=float) ** 2)[:, None]
        h = self._h / self.healing

        def rhs(i, y):
            r, n = self._r[i], self._density[i]
            theta, flux, sigma, flow = np.moveaxis(y, 1, 0)
            barrier = square / r ** 2
            return np.stack([
                flux / (n * r),
                n * r * (barrier * theta - 2.0 * w * sigma),
                flow / (n * r),
                n * r * ((barrier + 4.0 * self._speed[i] ** 2) * sigma
                         - 2.0 * w * theta)], axis=1)

        y = np.stack(waves)
        for step in range(self.n_steps):
            i = 2 * step
            k1 = rhs(i, y)
            k2 = rhs(i + 1, y + 0.5 * h * k1)
            k3 = rhs(i + 1, y + 0.5 * h * k2)
            k4 = rhs(i + 2, y + h * k3)
            y = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if step % 20 == 0:
                y[2] /= np.sqrt((y[2] ** 2).sum(axis=0))
                y[:2] -= (y[:2] * y[2]).sum(axis=1, keepdims=True) * y[2]
        return y

    def transfer(self, ms, omegas):
        """
        As `AcousticPocket.transfer`, with four matching conditions: the
        two evanescent waves, growing inside and decaying outside, take
        the amplitudes that make theta, sigma and both fluxes continuous.
        """

        ms = np.asarray(ms, dtype=int)
        omegas = np.asarray(omegas, dtype=float)
        w, k_in, c_in, n_in, k_out = self._wavenumbers(omegas)
        a, b = self._r[0], self._r[-1]
        kappa_in = np.sqrt(k_in ** 2 + 4.0 * c_in ** 2)
        kappa_out = np.sqrt(k_out ** 2 + 4.0)
        growing, _ = modified_log_derivatives(ms, kappa_in * a)
        _, decaying = modified_log_derivatives(ms, kappa_out * b)

        with np.errstate(over="ignore", invalid="ignore"):
            waves = self._phonons(ms, k_in, w, a, n_in)
            waves.append(self._evanescent(growing, kappa_in, w, n_in))
            y = self._carry_bogoliubov(ms, w, waves)
            columns = self._phonons(ms, k_out, w, b, 1.0)
            columns += [self._evanescent(decaying, kappa_out, w, 1.0), -y[2]]
            matrix = np.stack(columns, axis=1)           # row, column, m, w
            matrix = np.moveaxis(matrix, (0, 1), (-2, -1))
            scale = np.abs(matrix).max(axis=-2, keepdims=True)
            right = np.moveaxis(y[:2], (0, 1), (-1, -2))  # m, w, row, j or y
            found = np.linalg.solve(matrix / scale, right)
            found = found / np.swapaxes(scale, -1, -2)
            # from theta to u = sqrt(q) theta, the amplitude of the parent
            inside, outside = self._effective(omegas)
            unit = np.sqrt(inside / (outside * n_in))
        return (found[..., 0, 0] * unit, found[..., 1, 0] * unit,
                found[..., 0, 1] * unit, found[..., 1, 1] * unit)
