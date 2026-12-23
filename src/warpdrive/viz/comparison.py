# ==========================================================
# Comparison figures: Alcubierre against Van Den Broeck
#
# Author: Lorenzo Monti
# ==========================================================


# --- Third-party imports ---
import matplotlib.pyplot as plt
import numpy as np

# --- Local imports ---
from ..constants import C_LIGHT, G, L_PLANCK, M_SUN
from .figures import energy_norm, energy_ticks
from .style import (
    ACCENT,
    BG,
    EDGE,
    FG,
    TRACER,
    bubble_colormap,
    dark_axes,
    dark_figure,
    save,
    style_colorbar,
)


def _legend(ax, **kwargs):
    legend = ax.legend(facecolor=BG, edgecolor=EDGE, labelcolor=FG,
                       fontsize=8, **kwargs)
    legend.get_frame().set_alpha(0.85)
    return legend


def plot_metric_comparison(alcubierre, broeck, path, extent=1.3,
                           resolution=500, n_radial=20000):
    """
    The two spacetimes on identical axes, lengths in units of the
    Alcubierre radius.

    Top: energy density in the meridional plane, on one shared symmetric
    logarithmic colour scale. Bottom left: the density along a radius
    perpendicular to the motion, where both walls are crossed and the
    Alcubierre term is largest. Bottom right: the conformal factor and
    the proper radius l(r) = \\int_0^r B dr', which shows the pocket
    holding more space than its coordinate size.
    """

    scale = alcubierre.radius
    span = extent * scale
    grid = np.linspace(-span, span, resolution)
    X, RHO = np.meshgrid(grid, grid)

    maps = [alcubierre.energy_density(X, RHO, 0.0),
            broeck.energy_density(X, RHO, 0.0)]
    norm = energy_norm(np.concatenate([m.ravel() for m in maps]))

    fig, axes = dark_figure(2, 2, figsize=(12.0, 10.5))

    for ax, eps, metric in zip(axes[0], maps, (alcubierre, broeck)):
        mesh = ax.pcolormesh(X / scale, RHO / scale, eps,
                             cmap=bubble_colormap(), norm=norm,
                             shading="auto")
        ax.set_title(metric.name)
        ax.set_xlabel(r"$(x - x_s)/R_A$")
        ax.set_ylabel(r"$\rho / R_A$")
        ax.set_aspect("equal")
        dark_axes(ax)
    style_colorbar(fig.colorbar(mesh, ax=list(axes[0]), pad=0.02,
                                shrink=0.9, ticks=energy_ticks(norm)),
                   r"energy density  [J m$^{-3}$], symmetric log")

    # --- density along the transverse radius
    ax = axes[1, 0]
    r = np.linspace(0.0, span, n_radial)
    for metric, colour, style in ((alcubierre, ACCENT, "-"),
                                  (broeck, TRACER, "--")):
        ax.plot(r / scale, metric.energy_density(0.0, r, 0.0), style,
                color=colour, lw=1.6, label=metric.name)
    ax.set_yscale("symlog", linthresh=norm.linthresh)
    ax.set_ylim(-1.5 * norm.vmax, 1.5 * norm.vmax)
    ax.set_yticks(energy_ticks(norm, step=2))
    ax.axhline(0.0, color=FG, lw=0.6, alpha=0.4)
    ax.set_xlabel(r"$\rho / R_A$   (at $x = x_s$)")
    ax.set_ylabel(r"$\varepsilon$  [J m$^{-3}$], symmetric log")
    ax.set_title("Across both walls")
    dark_axes(ax)
    _legend(ax, loc="upper right")

    # --- conformal factor and proper radius
    ax = axes[1, 1]
    conformal = np.asarray(broeck.conformal_factor(r, 0.0, 0.0), dtype=float)
    proper = np.concatenate([[0.0], np.cumsum(
        0.5 * (conformal[1:] + conformal[:-1]) * np.diff(r))])

    ax.plot(r / scale, proper / scale, color=TRACER, lw=1.8,
            label=rf"{broeck.name}: $\ell(r) = \int_0^r B\,dr'$")
    ax.plot(r / scale, r / scale, color=ACCENT, lw=1.4, ls="-",
            label=rf"{alcubierre.name}: $\ell(r) = r$")
    ax.set_xlabel(r"coordinate radius  $r / R_A$")
    ax.set_ylabel(r"proper radius  $\ell / R_A$")
    ax.set_title("How much space the pocket holds")
    dark_axes(ax)
    _legend(ax, loc="lower right", bbox_to_anchor=(1.0, 0.08))

    twin = ax.twinx()
    twin.plot(r / scale, conformal, color=FG, lw=1.0, ls=":",
              label=r"$B(r)$, right axis")
    twin.set_yscale("log")
    twin.set_ylabel(r"$B(r)$", color=FG)
    twin.tick_params(colors=FG, labelsize=9)
    for spine in twin.spines.values():
        spine.set_color(EDGE)
    _legend(twin, loc="center right")

    fig.suptitle("Same shift wall, with and without a pocket", color=FG,
                 fontsize=14)
    return save(fig, path)


def plot_neck_scaling(scaling, path, paper_neck=3.0e-15):
    """
    Exotic and positive mass of Van Den Broeck bubbles against the neck
    radius, from a `NeckScaling`, with the Alcubierre bubble the neck
    replaces as a horizontal line.
    """

    R = scaling.neck_radius
    to_sun = 1.0 / (M_SUN * C_LIGHT ** 2)

    fig, ax = dark_figure(figsize=(8.5, 6.2))

    ax.loglog(R, -scaling.total_negative * to_sun, color=ACCENT, lw=2.6,
              label=r"total negative, $|M_-|$")
    ax.loglog(R, -scaling.wall * to_sun, color=ACCENT, lw=1.2, ls="--",
              label=r"shift wall, $\propto R^2$")
    ax.loglog(R, -scaling.transition_negative * to_sun, color=FG, lw=1.2,
              ls=":", label=r"transition of $B$, negative")
    ax.loglog(R, scaling.transition_positive * to_sun, color=TRACER, lw=2.0,
              label=r"transition of $B$, positive $M_+$")
    ax.axhline(-scaling.alcubierre * to_sun, color="#ff6b6b", lw=1.6,
               label="Alcubierre bubble as large as the pocket")
    ax.axvline(paper_neck, color=FG, lw=0.8, alpha=0.5)
    ax.annotate("1999 paper", (paper_neck, 1.0), (4.0 * paper_neck, 1e4),
                color=FG, fontsize=8,
                arrowprops=dict(color=FG, arrowstyle="->", lw=0.8))

    ax.set_xlabel(r"neck radius $R$  [m]")
    ax.set_ylabel(r"mass  [$M_\odot$]")
    ax.set_title("Shrinking the neck: the wall pays less,\n"
                 "the pocket's transition region sets the floor")
    dark_axes(ax)
    _legend(ax, loc="center right")

    fig.tight_layout()
    return save(fig, path)


def plot_pocket_throat(broeck, path, n_points=40001):
    """
    The throat of the pocket, against the proper radial distance from its
    centre: the areal radius A = B r on top, the radial null contraction
    eps + p_r below, in units of c^4 / 8 pi G per square metre.

    A pocket larger inside than outside forces A to fall and rise again;
    at its minimum, the throat, A is convex in proper distance and the
    null energy condition fails. The region round the maximum of A, where
    it holds, balances the violation exactly in the integral
    int (eps + p_r) A dl = 0.
    """

    inner = broeck.inner_radius
    outer = inner + broeck.thickness
    r = np.linspace(0.8 * inner, outer + 0.25 * broeck.thickness, n_points)
    conformal = broeck.conformal_profile(r)
    proper = np.concatenate([[0.0], np.cumsum(
        0.5 * (conformal[1:] + conformal[:-1]) * np.diff(r))])
    proper += float(broeck.conformal_profile(0.0)) * r[0]
    areal = broeck.areal_radius(r)
    unit = C_LIGHT ** 4 / (8.0 * np.pi * G)
    null = broeck.pocket_null_energy(r) / unit

    radius, throat_areal = broeck.throat()
    throat_proper = float(np.interp(radius, r, proper))
    peak = int(np.argmax(areal * (r <= radius)))

    fig, (top, bottom) = dark_figure(2, 1, figsize=(8.5, 7.0), sharex=True)

    top.plot(proper, areal, color=TRACER, lw=2.0,
             label=r"areal radius $A = B\,r$")
    top.plot(proper, proper, color=FG, lw=0.8, ls="--", alpha=0.5,
             label=r"flat space, $A = \ell$")
    top.plot(throat_proper, throat_areal, "o", color=ACCENT, ms=7,
             label=f"throat: A = {throat_areal:.2f} m")
    top.plot(proper[peak], areal[peak], "s", color="#ff9f43", ms=6,
             label=f"maximum: A = {areal[peak]:.1f} m")
    top.set_ylabel(r"$A$  [m]")
    top.set_title("The pocket is a throat: A falls to a minimum and "
                  "rises again")
    dark_axes(top)
    _legend(top, loc="upper right")

    bottom.plot(proper, null, color=ACCENT, lw=1.6)
    bottom.fill_between(proper, null, 0.0, where=null < 0.0, color=ACCENT,
                        alpha=0.25, label="null energy condition violated")
    bottom.fill_between(proper, null, 0.0, where=null > 0.0, color="#ff9f43",
                        alpha=0.25, label="null energy condition holds")
    bottom.axhline(0.0, color=FG, lw=0.6, alpha=0.4)
    bottom.axvline(throat_proper, color=ACCENT, lw=0.8, ls=":")
    bottom.set_yscale("symlog", linthresh=1e-3)
    bottom.set_xlabel(r"proper distance from the centre  $\ell$  [m]")
    bottom.set_ylabel(r"$(\varepsilon + p_r)\,/\,(c^4/8\pi G)$  [m$^{-2}$]")
    bottom.set_title(r"$\varepsilon + p_r = -\frac{c^4}{8\pi G}\,"
                     r"\frac{2}{A}\,\frac{d^2A}{d\ell^2}$, "
                     "independent of the speed of the bubble")
    dark_axes(bottom)
    _legend(bottom, loc="lower left")

    fig.tight_layout()
    return save(fig, path)


def plot_energy_floor(path, pocket_radius=100.0, outer_radius=20.0,
                      orders=(10, 80), n_inner=40):
    """
    The net E_tot of Van Den Broeck transition regions against the lower
    bounds of section 3b, in solar masses.

    Left: at fixed proper pocket radius P and outer radius b, polynomial
    profiles of several orders against the inner radius a, above the
    Dirichlet bound for each a, whose minimum over a is the floor
    (2 c^4/G)(P - b), reached at a* = b^2/P. Right: the floor against the
    excess P - b, with the default and the 1999 configurations and the
    energy of their actual profiles.
    """

    # local imports keep viz free of a hard dependency on diagnostics
    from ..diagnostics import pocket_energy_floor
    from ..metrics.broeck import BroeckMetric

    to_sun = 1.0 / (M_SUN * C_LIGHT ** 2)
    P, b = pocket_radius, outer_radius
    floor, best = pocket_energy_floor(P, b)

    inner = np.geomspace(0.02 * b, 0.9 * b, n_inner)
    bound = [BroeckMetric(speed=C_LIGHT, inner_radius=a, thickness=b - a,
                          alpha=P / a - 1.0).pocket_energy_bound()
             for a in inner]

    fig, (left, right) = dark_figure(1, 2, figsize=(12.5, 5.0))
    colours = plt.get_cmap("plasma")(np.linspace(0.3, 0.8, len(orders)))
    for order, colour in zip(orders, colours):
        actual = [BroeckMetric(speed=C_LIGHT, inner_radius=a,
                               thickness=b - a, alpha=P / a - 1.0,
                               order=order).transition_energy_budget().net
                  for a in inner]
        left.loglog(inner, np.array(actual) * to_sun, color=colour, lw=1.8,
                    label=f"polynomial profile, n = {order}")
    left.loglog(inner, np.array(bound) * to_sun, color=ACCENT, lw=2.2,
                label="Dirichlet bound at each a")
    left.axhline(floor * to_sun, color=FG, lw=1.0, ls="--",
                 label=r"floor $2c^4(P - b)/G$")
    left.plot(best, floor * to_sun, "o", color=FG, ms=6)
    left.annotate(r"$a^* = b^2/P$", (best, floor * to_sun),
                  (best * 0.3, floor * to_sun * 1.6), color=FG, fontsize=9,
                  arrowprops=dict(color=FG, arrowstyle="->", lw=0.8))
    left.set_xlabel(r"inner radius of the transition  $a$  [m]")
    left.set_ylabel(r"net $E_\mathrm{tot}$  [$M_\odot$]")
    left.set_title(f"P = {P:g} m, b = {b:g} m: no profile goes below "
                   "the bound")
    dark_axes(left)
    _legend(left, loc="upper left")

    excess = np.geomspace(1e-2, 1e4, 200)
    right.loglog(excess, 2.0 * C_LIGHT ** 4 / G * excess * to_sun,
                 color=FG, lw=1.2, ls="--", label="floor")
    for metric, name, colour in (
            (BroeckMetric(speed=C_LIGHT), "default", TRACER),
            (BroeckMetric.from_paper(), "1999 paper", ACCENT)):
        outer = metric.inner_radius + metric.thickness
        gap = metric.pocket_proper_radius() - outer
        actual = metric.transition_energy_budget().net * to_sun
        right.plot(gap, actual, "o", color=colour, ms=7,
                   label=f"{name}: actual profile")
        right.plot(gap, pocket_energy_floor(
            metric.pocket_proper_radius(), outer)[0] * to_sun, "x",
            color=colour, ms=8)
    right.set_xlabel(r"excess of the pocket over its outside  $P - b$  [m]")
    right.set_ylabel(r"net $E_\mathrm{tot}$  [$M_\odot$]")
    right.set_title("The floor grows with how much larger the pocket is "
                    "inside")
    dark_axes(right)
    _legend(right, loc="upper left")

    fig.tight_layout()
    return save(fig, path)


def plot_quantum_inequality(path, pocket_radius=100.0, n_thickness=40,
                            n_points=100000):
    """
    Margin of the Ford-Roman quantum inequality, |peak density| / |limit|,
    for Van Den Broeck transition regions of thickness D~ = R~ enclosing a
    pocket of fixed proper radius P, so alpha = P / D~ - 1.

    The margin grows roughly as D~^2 (the peak goes as 1/D~^2, the limit
    as 1/r_c^4 ~ 1/D~^4), with a slow drift from the position of the peak,
    which moves with alpha. The inequality holds below the thickness where
    the margin crosses 1, and the curvature radius falls below the Planck
    length a little further down: the window between the two is where the
    1999 check sits. Both of its configurations have P = 100 m.

    Left: the margin against D~, with the two configurations of the paper
    and both thresholds. Right: the curvature radius in Planck lengths
    against the same axis.
    """

    # local imports keep viz free of a hard dependency on diagnostics
    from ..diagnostics import quantum_inequality_check
    from ..metrics.broeck import BroeckMetric

    def pocket(thickness):
        return BroeckMetric(speed=C_LIGHT, radius=3.0 * thickness,
                            sigma=1.0e2 / thickness,
                            inner_radius=thickness, thickness=thickness,
                            alpha=pocket_radius / thickness - 1.0)

    thickness = np.geomspace(1.0e-35, 1.0e-12, n_thickness)
    checks = [quantum_inequality_check(pocket(d), n_points=n_points,
                                       n_speeds=1) for d in thickness]
    margin = np.array([c.margin for c in checks])
    curvature = np.array([c.curvature_radius for c in checks]) / L_PLANCK

    # both curves are power laws to high accuracy: interpolate in log-log
    log_d = np.log(thickness)
    holds = float(np.exp(np.interp(0.0, np.log(margin), log_d)))
    planck = float(np.exp(np.interp(0.0, np.log(curvature), log_d)))

    fig, (left, right) = dark_figure(1, 2, figsize=(12.5, 5.0))
    for ax in (left, right):
        ax.axvspan(planck, holds, color=TRACER, alpha=0.15, lw=0,
                   label="inequality holds, $r_c > \\ell_P$")
        ax.axvline(holds, color=TRACER, lw=1.0, ls="--")
        ax.axvline(planck, color=FG, lw=1.0, ls=":")

    left.loglog(thickness, margin, color=ACCENT, lw=2.0,
                label="margin, observers at rest")
    left.axhline(1.0, color=FG, lw=1.0, ls="--")
    for d, name in ((1.0e-15, "eq. (7): energies"),
                    (1.0e-32, "eq. (22): the check")):
        check = quantum_inequality_check(pocket(d), n_points=n_points,
                                         n_speeds=1)
        left.plot(d, check.margin, "o", color=FG, ms=7)
        left.annotate(f"{name}\n{check.margin:.1e}", (d, check.margin),
                      (d * 30.0, check.margin * 1e-4), color=FG,
                      fontsize=9,
                      arrowprops=dict(color=FG, arrowstyle="->", lw=0.8))
    left.set_xlabel(r"thickness of the transition  $\tilde\Delta = \tilde R$  [m]")
    left.set_ylabel(r"$|\rho_\mathrm{peak}|\,/\,|\rho_\mathrm{QI}|$")
    left.set_title(f"P = {pocket_radius:g} m: the inequality holds only "
                   f"below {holds:.1e} m")
    dark_axes(left)
    _legend(left, loc="upper left")

    right.loglog(thickness, curvature, color=ACCENT, lw=2.0,
                 label=r"smallest curvature radius $r_c$")
    right.axhline(1.0, color=FG, lw=1.0, ls=":")
    right.set_xlabel(r"thickness of the transition  $\tilde\Delta = \tilde R$  [m]")
    right.set_ylabel(r"$r_c\,/\,\ell_P$")
    right.set_title(f"...and r_c reaches the Planck length at {planck:.1e} m")
    dark_axes(right)
    _legend(right, loc="upper left")

    fig.tight_layout()
    return save(fig, path)


def plot_curvature_bound(path, pocket_radius=100.0, outer_radius=20.0,
                         orders=(4, 10, 20, 40, 80, 160), n_inner=12,
                         n_points=100000):
    """
    What a bound on the curvature radius costs.

    Left: net E_tot over the floor (2 c^4/G)(P - b) against the smallest
    curvature radius r_c, at fixed proper pocket radius P and outer radius
    b. Polynomial profiles of several orders, each for a range of inner
    radii, against `ConePocket`, which stays on the floor up to a
    correction of order r_c^2: the bound on r_c does not force the
    factor the polynomials pay.

    Right: D~ / r_c of the polynomial against its order n, for the
    alpha = 1e34 of the first arXiv versions of the 1999 paper and the
    alpha = 1e17 of its published eq. (7), with the paper's n = 80.
    """

    # local imports keep viz free of a hard dependency on diagnostics
    from ..diagnostics import (ConePocket, curvature_radius_by_order,
                               pocket_energy_floor)
    from ..metrics.broeck import BroeckMetric

    P, b = pocket_radius, outer_radius
    floor, _ = pocket_energy_floor(P, b)

    fig, (left, right) = dark_figure(1, 2, figsize=(12.5, 5.0))
    colours = plt.get_cmap("plasma")(np.linspace(0.15, 0.85, len(orders)))
    for order, colour in zip(orders, colours):
        radii, energies = [], []
        for a in np.geomspace(0.05 * b, 0.9 * b, n_inner):
            pocket = BroeckMetric(speed=C_LIGHT, inner_radius=a,
                                  thickness=b - a, alpha=P / a - 1.0,
                                  order=order)
            radii.append(pocket.curvature_radius(n_points)[0])
            energies.append(pocket.transition_energy_budget(n_points).net)
        left.loglog(np.array(radii) / b, np.array(energies) / floor, "o-",
                    color=colour, ms=3, lw=1.0,
                    label=f"polynomial, n = {order}")

    r_min = np.geomspace(1e-4, 0.45, 200) * b
    cone = [ConePocket(P, b, r).energy() / floor for r in r_min]
    left.loglog(r_min / b, cone, color=ACCENT, lw=2.4,
                label="rounded cone")
    left.axhline(1.0, color=FG, lw=1.0, ls="--",
                 label=r"floor $2c^4(P - b)/G$")
    left.set_xlabel(r"smallest curvature radius  $r_c / b$")
    left.set_ylabel(r"net $E_\mathrm{tot}$ / floor")
    left.set_title(f"P = {P:g} m, b = {b:g} m: the curvature bound "
                   "costs almost nothing")
    dark_axes(left)
    _legend(left, loc="upper right", ncol=2)

    orders_scan = np.arange(10, 161)
    for alpha, name, colour in ((1.0e34, r"$\alpha = 10^{34}$ (v1-v4)",
                                 ACCENT),
                                (1.0e17, r"$\alpha = 10^{17}$, eq. (7)",
                                 TRACER)):
        ratios = curvature_radius_by_order(alpha, orders_scan, n_points)
        k = int(np.argmin(ratios))
        right.semilogy(orders_scan, ratios, color=colour, lw=2.0,
                       label=f"{name}: best n = {orders_scan[k]}")
        right.plot(orders_scan[k], ratios[k], "o", color=colour, ms=6)
    right.axvline(80, color=FG, lw=1.0, ls=":", label="the paper's n = 80")
    right.set_xlabel("order of the polynomial  $n$")
    right.set_ylabel(r"$\tilde\Delta / r_c$  (smaller is smoother)")
    right.set_title("n = 80 is optimal only for the first configuration")
    dark_axes(right)
    _legend(right, loc="upper right")

    fig.tight_layout()
    return save(fig, path)


def plot_pocket_cavity(metric, path, n_steps=4000, n_k=20000):
    """
    The pocket as a cavity behind its throat, for a massless scalar.

    Left: single-pass transmission Gamma_l(k) of the throat for several l,
    each falling off once l exceeds k A_min. Centre: the interior weight
    1/N_0 of the s-wave, the only one reaching the centre, a Fabry-Perot
    comb whose running average stays at 1: no steady-state shielding.
    Right: intensity a time t after a stationary flux is switched on,
    off centre, rising to the bright fraction rays give within a few
    round trips and then only as trapped modes tunnel in.
    """

    # local imports keep viz free of a hard dependency on the solver
    from ..waves import PocketWaves, bright_fraction, riccati_bessel

    waves = PocketWaves(metric, n_steps=n_steps)
    _, throat = metric.throat()
    trip = 2.0 * waves.pocket_radius / C_LIGHT

    fig, (left, centre, right) = dark_figure(1, 3, figsize=(16.0, 4.8))

    ks = np.linspace(0.05, 4.0, 400)
    ells = (0, 10, 20, 30, 40)
    gamma = waves.transmission(ells, ks)
    colours = plt.get_cmap("plasma")(np.linspace(0.15, 0.85, len(ells)))
    for ell, row, colour in zip(ells, gamma, colours):
        left.plot(ks * throat, row, color=colour, lw=1.8, label=f"l = {ell}")
    left.set_xlabel(r"$k A_\mathrm{min}$")
    left.set_ylabel(r"single-pass transmission $\Gamma_\ell$")
    left.set_title("The throat lets in l below k A_min")
    dark_axes(left)
    _legend(left, loc="lower right")

    ks = np.linspace(0.5, 2.5, n_k)
    weight = waves.interior_weight([0], ks)[0]
    window = max(1, int(round(3.0 * np.pi / waves.pocket_radius
                              / (ks[1] - ks[0]))))
    running = np.convolve(weight, np.ones(window) / window, mode="same")
    centre.semilogy(ks, weight, color=ACCENT, lw=0.8,
                    label=r"$1/N_0$ at the centre")
    centre.semilogy(ks[window:-window], running[window:-window], color=FG,
                    lw=1.6, label="average over three resonance spacings")
    centre.axhline(1.0, color=FG, lw=0.8, ls=":")
    centre.set_xlabel(r"$k = \omega / c$  [m$^{-1}$]")
    centre.set_ylabel("intensity / incident intensity")
    centre.set_title("A closed cavity: a comb that averages to 1")
    dark_axes(centre)
    _legend(centre, loc="lower right")

    ks = np.linspace(3.0, 3.5, 15)
    times = trip * np.logspace(-0.5, 8.0, 200)
    for rho, colour in ((30.0, TRACER), (60.0, ACCENT)):
        lmax = int(ks.max() * rho) + 40
        ell_range = np.arange(lmax + 1)
        j, _, _, _ = riccati_bessel(lmax, ks * rho)
        weights = (2.0 * ell_range[:, None] + 1.0) * (j / (ks * rho)) ** 2
        tau = waves.fill_time(ell_range, ks)
        with np.errstate(over="ignore", invalid="ignore"):
            filled = [np.mean(np.sum(weights * np.nan_to_num(
                -np.expm1(-t / tau), nan=0.0), axis=0)) for t in times]
        right.loglog(times / trip, filled, color=colour, lw=2.0,
                     label=f"rho = {rho:g} m")
        right.axhline(bright_fraction(rho, throat), color=colour, lw=1.0,
                      ls="--")
    right.axhline(1.0, color=FG, lw=0.8, ls=":", label="filled cavity")
    right.set_xlabel("time since the flux is switched on  [round trips]")
    right.set_ylabel("intensity / incident intensity")
    right.set_title("Off centre: the ray limit (dashed), then slow tunnelling")
    dark_axes(right)
    _legend(right, loc="lower right")

    fig.tight_layout()
    return save(fig, path)


def plot_acoustic_pocket(path, radius=20.0, n_steps=2000, healing=1.0):
    """
    The acoustic Van Den Broeck pocket in a 2D condensate, in units of the
    healing length and the speed of sound outside (xi_out = c_out = 1).

    Left: the s-wave comb at the centre for B = 2, as records of growing
    duration T resolve it, below the Bogoliubov cutoff k xi_in = 1, i.e.
    w = 1 / B^2. Centre: its contrast against T, in round trips, for
    three values of B. Right: intensity near the edge after a flux is
    switched on, behind a throat and in a slow-sound cavity without one.
    The Bogoliubov dispersion is included in the local-index
    approximation unless `healing` is None.
    """

    # local imports keep viz free of a hard dependency on the solver
    from ..acoustic import AcousticPocket
    from ..metrics.broeck import BroeckMetric

    def pocket(ratio, thickness=1.0, order=80):
        metric = BroeckMetric(speed=10.0 * C_LIGHT,
                              radius=20.0 * (radius + thickness),
                              sigma=10.0, inner_radius=radius,
                              thickness=thickness, alpha=ratio - 1.0,
                              order=order)
        return AcousticPocket(metric, 1.0, 1.0, n_steps, healing=healing)

    fig, (left, centre, right) = dark_figure(1, 3, figsize=(16.0, 4.8))
    omegas = np.linspace(0.005, 0.45, 2500)

    sharp = pocket(2.0)
    trip = 2.0 * sharp.inner / sharp.c_in
    cutoff = 0.25
    colours = plt.get_cmap("plasma")(np.linspace(0.2, 0.85, 3))
    weight = sharp.interior_weight([0], omegas)[0]
    left.plot(omegas / cutoff, weight, color=FG, lw=0.8, alpha=0.6,
              label="infinite record")
    for turns, colour in zip((1.0, 2.0, 5.0), colours):
        left.plot(omegas / cutoff, sharp.measured_spectrum(
                      omegas, turns * trip, weight),
                  color=colour, lw=1.8, label=f"T = {turns:g} round trips")
    left.axvspan(1.0, 1.6, color=FG, alpha=0.08, lw=0)
    left.text(1.03, 0.04, "beyond the Bogoliubov\ncutoff: no analogue",
              color=FG, fontsize=8, transform=left.get_xaxis_transform())
    left.set_xlim(0.0, 1.6)
    left.set_xlabel(r"$\omega / \omega_c$,  $\omega_c = c_\mathrm{in}/\xi_\mathrm{in}$")
    left.set_ylabel("intensity at the centre / incident")
    left.set_title("B = 2, Bogoliubov: the comb after two round trips")
    dark_axes(left)
    _legend(left, loc="upper left", ncol=2)

    turns = np.linspace(0.3, 6.0, 30)
    for ratio, colour in zip((1.5, 2.0, 3.0), colours):
        cavity = pocket(ratio)
        trip_b = 2.0 * cavity.inner / cavity.c_in
        cut = 1.0 / ratio ** 2
        grid = np.linspace(0.005, 1.8 * cut, 1500)
        inside = (grid > 0.3 * cut) & (grid < cut)
        weight_b = cavity.interior_weight([0], grid)[0]
        contrast = []
        for n in turns:
            spectrum = cavity.measured_spectrum(grid, n * trip_b,
                                                weight_b)[inside]
            contrast.append(spectrum.max() / spectrum.min())
        centre.plot(turns, contrast, color=colour, lw=2.0,
                    label=f"B = {ratio:g}")
    centre.axhline(2.0, color=FG, lw=0.8, ls=":")
    centre.set_xlabel("record duration T  [round trips]")
    centre.set_ylabel("comb contrast, peak / valley")
    centre.set_title("A low-finesse cavity forms in about one trip")
    dark_axes(centre)
    _legend(centre, loc="upper left")

    smooth = pocket(2.0, thickness=60.0, order=3)
    band_w = np.linspace(0.125, 0.25, 20)
    times = np.logspace(-0.3, 2.3, 60)
    for rho, style in ((15.0, "-"), (18.0, "--")):
        for cavity, name, colour in ((sharp, "throat", ACCENT),
                                     (smooth, "no throat", TRACER)):
            filled = cavity.filled_intensity(rho, band_w,
                                             times * trip).mean(axis=-1)
            right.semilogx(times, filled, color=colour, lw=2.0, ls=style,
                           label=f"{name}, rho = {rho / radius:.2f} R~")
    right.axhline(1.0, color=FG, lw=0.8, ls=":")
    right.set_xlabel("time since the flux is switched on  [round trips]")
    right.set_ylabel("intensity / incident intensity")
    right.set_title("Behind a throat the edge stays darker")
    dark_axes(right)
    _legend(right, loc="lower right")

    fig.tight_layout()
    return save(fig, path)


def plot_acoustic_edge(path, n_steps=800):
    """
    How wide an edge the throat signature survives: intensity at 0.9 R~
    of a B = 2 pocket, full Bogoliubov-de Gennes equations, in units
    xi_out = c_out = 1, for a cubic edge (n = 3) and w in the upper half
    of the band below the cutoff.

    Left: two round trips after a flux is switched on, against the 10-90
    width of the edge, for three sizes of the pocket. Right: for an edge
    of 3.6 xi, against the length of the record mu_in T / h, from one
    round trip on. A cavity without a throat is at 1; the dotted line is
    the ray value (2 / pi) arcsin(1 / (0.9 B)) of a thin edge.
    """

    # local imports keep viz free of a hard dependency on the solver
    from ..acoustic import BogoliubovPocket
    from ..metrics.broeck import BroeckMetric

    ratio, rho = 2.0, 0.9
    band = np.linspace(0.125, 0.25, 12)
    sizes = (20.0, 40.0, 80.0)
    colours = plt.get_cmap("plasma")(np.linspace(0.2, 0.85, len(sizes)))
    # w (3 - 2 w) = 0.9 and 0.1 are 0.608 apart
    width = 0.608

    def pocket(radius, thickness, nu):
        metric = BroeckMetric(speed=10.0 * C_LIGHT,
                              radius=20.0 * (radius + thickness),
                              sigma=10.0, inner_radius=radius,
                              thickness=thickness, alpha=ratio - 1.0,
                              order=3)
        return BogoliubovPocket(metric, 1.0, 1.0, nu, n_steps)

    fig, (left, right) = dark_figure(1, 2, figsize=(13.0, 4.8))
    edges = np.array([0.5, 1.5, 3.0, 4.5, 6.0, 8.0, 10.0, 13.0, 16.0])
    for radius, colour in zip(sizes, colours):
        trip = 2.0 * radius * ratio
        for nu, style in ((1.0, "-"), (0.0, "--")):
            seen = [pocket(radius, d, nu).filled_intensity(
                        rho * radius, band, 2.0 * trip).mean()
                    for d in edges]
            left.plot(width * edges, seen, color=colour, lw=2.0, ls=style,
                      label=f"R~ = {radius:g} xi" if nu else None)

        # mu_in T / h = c_in^2 T / 2 pi in these units
        times = trip * np.logspace(0.0, 1.0, 25)
        filled = pocket(radius, 6.0, 1.0).filled_intensity(
            rho * radius, band, times).mean(axis=-1)
        right.semilogx(times / (2.0 * np.pi * ratio ** 2), filled,
                       color=colour, lw=2.0, label=f"R~ = {radius:g} xi")

    left.axvspan(0.0, 1.0, color=FG, alpha=0.08, lw=0)
    left.text(0.15, 0.32, "uniform coupling needs\na trap above m c^2",
              color=FG, fontsize=8)
    left.set_xlim(0.0, width * edges[-1])
    left.set_xlabel(r"width of the edge, 10-90%  [$\xi_\mathrm{out}$]")
    left.set_ylabel("intensity at 0.9 R~ / incident")
    left.set_title("Two round trips: a wide edge hides the throat\n"
                   "(solid: uniform coupling, dashed: uniform density)",
                   fontsize=10)
    right.axvspan(1.8, 3.1, color=FG, alpha=0.12, lw=0)
    right.text(1.85, 0.32, "published\nset-ups", color=FG, fontsize=8)
    right.set_xlabel(r"length of the record, $\mu_\mathrm{in}T/h$")
    right.set_title("Edge of 3.6 xi: a larger pocket shows it,\n"
                    "in a longer record", fontsize=10)
    ray = 2.0 / np.pi * np.arcsin(1.0 / (rho * ratio))
    for axes in (left, right):
        axes.axhline(1.0, color=FG, lw=0.8, ls=":")
        axes.axhline(ray, color=FG, lw=0.8, ls=":")
        axes.set_ylim(0.3, 1.04)
        dark_axes(axes)
        _legend(axes, loc="lower right")

    fig.tight_layout()
    return save(fig, path)


def plot_pocket_inference(path):
    """
    What records of two round trips say about the throat of a pocket with
    B = 2, R~ = 40 and an edge 3.65 wide (10-90%), in units of xi_out.

    Left: smallest standard error on the throat against the number of
    runs, from the centre alone and with three points near the edge.
    Right: the throat found in noiseless data of three shapes of the
    edge, minus the true one, against how much worse than the true shape
    the assumed one fits 1000 runs; the number is the assumed order.
    """

    # local imports keep viz free of a hard dependency on the solver
    from ..inference import PocketExperiment

    radii, orders = (20.0, 30.0, 36.0), (3, 4, 5, 7, 10)

    def thickness(order):
        w = np.linspace(0.0, 1.0, 20001)
        rise = order * w ** (order - 1) - (order - 1) * w ** order
        return 3.65 / (w[np.argmax(rise > 0.9)] - w[np.argmax(rise > 0.1)])

    fig, (left, right) = dark_figure(1, 2, figsize=(13.0, 4.8))
    truth = np.array([2.0, 40.0, thickness(3), 0.0])
    runs = np.logspace(1.7, 4.3, 30)
    for where, name, colour in (((), "centre alone", TRACER),
                                (radii, "centre and three points", ACCENT)):
        error = PocketExperiment(320.0, where, runs=1).bounds(truth)[1]
        left.loglog(runs, error / np.sqrt(runs), color=colour, lw=2.0,
                    label=name)
    left.set_xlabel("number of runs averaged, N")
    left.set_ylabel(r"error on the throat  [$\xi_\mathrm{out}$]")
    left.set_title("Smallest error of any unbiased method", fontsize=10)

    models = {n: PocketExperiment(320.0, radii, order=n) for n in orders}
    error = models[3].bounds(truth)[1]
    right.axhspan(-error, error, color=FG, alpha=0.12, lw=0.0)
    right.axvline(9.0, color=FG, lw=1.0, ls="--")
    right.text(9.7, 0.7, "rejected by\n1000 runs", color=FG, fontsize=8)
    colours = plt.get_cmap("plasma")(np.linspace(0.2, 0.85, 3))
    for true_order, colour in zip((3, 5, 10), colours):
        actual = np.array([2.0, 40.0, thickness(true_order), 0.0])
        data = models[true_order].covariance(actual)
        place = orders.index(true_order)
        # away from the true order, each fit starts from the previous one
        for path_of_orders in (orders[place + 1:], orders[:place][::-1]):
            near = actual[:3]
            for order in path_of_orders:
                model = models[order]
                fit = model.fit(data, model.scan([near]))
                near = fit.parameters[:3]
                shift = fit.throat - models[true_order].throat(actual)
                right.plot(fit.misfit, shift, "o", ms=6, color=colour)
                right.annotate(str(order), (fit.misfit, shift), color=FG,
                               xytext=(6, 4), textcoords="offset points",
                               fontsize=8)
        right.plot([], [], "o", color=colour,
                   label=f"true edge of order {true_order}")
    right.set_xscale("log")
    right.set_xlabel(r"$\Delta\chi^2$ of the wrong shape, 1000 runs")
    right.set_ylabel(r"throat found $-$ true  [$\xi_\mathrm{out}$]")
    right.set_title("A wrong shape of the edge that moves the throat much\n"
                    "also fits visibly worse", fontsize=10)
    for axes in (left, right):
        dark_axes(axes)
    _legend(left, loc="lower left")
    _legend(right, loc="upper left")

    fig.tight_layout()
    return save(fig, path)
