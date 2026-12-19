# -*- coding: utf-8 -*-
"""Animations for CHEM 522 Quiz 5 (Lectures 13-15). fn(fig, t, P, S, **kw), P eases 0->1 after an event."""
import numpy as np
from matplotlib.patches import Rectangle

from anims_core import *  # noqa: F401,F403
from anims_core import _plain, _plot_ax, _arrow, _t, _box, _rect, _dot


def _canvas(fig, ylim=(0, 7)):
    return _plain(fig, (0.02, 0.02, 0.96, 0.96), (0, 10), ylim, equal=False)


# ---------------------------------------------------------------- L13
def shg_wave(fig, t, P, S):
    """E(t) in, P(t) out: the E^2 term rides at twice the frequency."""
    x = np.linspace(0, 4 * np.pi, 600)
    E = np.cos(x)
    ax1 = _plot_ax(fig, (0.1, 0.58, 0.86, 0.36), (0, 4 * np.pi), (-1.4, 1.4), None, "field $E$")
    ax1.set_xticks([])
    ax1.plot(x, E, color=TEAL, lw=3)
    _t(ax1, 0.3, 1.05, "input at $\\omega$", 1, size=19, color=TEAL)
    ax2 = _plot_ax(fig, (0.1, 0.1, 0.86, 0.38), (0, 4 * np.pi), (-1.3, 2.4), "time", "polarization $P$")
    ax2.set_xticks([])
    a = P("lin")
    ax2.plot(x, E, color=TEAL, lw=2.5, alpha=a)
    b = P("sq")
    if b > 0:
        ax2.plot(x, E + 0.6 * b * E ** 2, color=INK, lw=3)
    c = P("split")
    if c > 0:
        ax2.plot(x, 0.3 * np.ones_like(x), color=MUTED, lw=2, ls="--", alpha=c)
        ax2.plot(x, 0.3 * np.cos(2 * x) - 0.9, color=RED, lw=3, alpha=c)
        _t(ax2, 6.6, 1.95, "red: $\\cos 2\\omega t$ part", c, size=18, color=RED)
        _t(ax2, 0.2, 1.95, "dashed: DC part", c, size=18, color=MUTED)


def wn_bars(fig, t, P, S, a=11521, b=2890, la="868 nm", lb="3.46 µm"):
    """Wavenumbers stack like lengths; wavelengths do not."""
    ax = _plot_ax(fig, (0.12, 0.14, 0.84, 0.8), (0, 4.6), (0, 16000), None, "wavenumber (cm$^{-1}$)")
    ax.set_xticks([0.7, 1.9, 3.1, 4.1])
    ax.set_xticklabels([la, lb, "SFG", "DFG"], fontsize=17)
    pa, pb = P("a"), P("b")
    ax.bar([0.7], [a * pa], 0.7, color=TEAL)
    _t(ax, 0.7, a * pa + 300, "%s" % format(a, ","), pa, size=18, ha="center")
    ax.bar([1.9], [b * pb], 0.7, color=AMBER)
    _t(ax, 1.9, b * pb + 300, "%s" % format(b, ","), pb, size=18, ha="center")
    s = P("sum", 1.0)
    if s > 0:
        ax.bar([3.1], [a * s], 0.7, color=TEAL, alpha=0.9)
        ax.bar([3.1], [b * s], 0.7, bottom=[a * s], color=AMBER, alpha=0.9)
        _t(ax, 3.1, (a + b) * s + 300, "%s" % format(a + b, ","), s, size=18, ha="center", fontweight="bold")
    d = P("diff", 1.0)
    if d > 0:
        ax.bar([4.1], [(a - b) * d], 0.7, color=PURPLE, alpha=0.85)
        _t(ax, 4.1, (a - b) * d + 300, "%s" % format(a - b, ","), d, size=18, ha="center")


def tp_focus(fig, t, P, S):
    """Excitation per plane through a focus: one-photon flat, two-photon peaked."""
    z = np.linspace(-5, 5, 400)
    I = 1 / (1 + z ** 2)          # on-axis intensity, zR = 1
    one = np.ones_like(z)         # total one-photon excitation per plane: power is the same in every plane
    two = I                       # per plane, integral of I^2 over the beam area goes as 1/w^2, i.e. as I
    ax = _plot_ax(fig, (0.12, 0.14, 0.84, 0.78), (-5, 5), (0, 1.35), "depth $z$ (Rayleigh ranges)",
                  "excitation per plane")
    ax.set_yticks([])
    a = P("one")
    ax.plot(z, one * 0.9, color=TEAL, lw=3.5, alpha=a)
    _t(ax, -4.8, 1.0, "one-photon: same in every plane", a, size=18, color=TEAL)
    b = P("two")
    ax.fill_between(z, 0, 0.9 * two, color=RED, alpha=0.25 * b, lw=0)
    ax.plot(z, 0.9 * two, color=RED, lw=3.5, alpha=b)
    _t(ax, 1.0, 0.55, "two-photon: only\nnear the focus", b, size=18, color=RED)
    c = P("half")
    _t(ax, -4.8, 1.2, "$w_0$ halved: $I$ ×4, rate ×$4^2$ = 16", c, size=20, fontweight="bold")


def phase(fig, t, P, S):
    """SHG intensity vs crystal length: oscillates with dk, grows as L^2 with dk = 0."""
    L = np.linspace(0, 6, 500)
    Lc = 1.0
    ax = _plot_ax(fig, (0.12, 0.14, 0.84, 0.78), (0, 6), (0, 4.2), "crystal length $L$ (in $L_c$)",
                  "SHG intensity")
    ax.set_yticks([])
    a = P("dk")
    ax.plot(L, np.sin(np.pi * L / (2 * Lc)) ** 2, color=RED, lw=3.5, alpha=a)
    _t(ax, 0.1, 1.45, "$\\Delta k \\neq 0$: grows to $L_c$, then gives it back", a, size=18, color=RED)
    for k in (1, 3, 5):
        ax.plot([k, k], [0, 1], color=RED, lw=1.2, ls=":", alpha=a)
    b = P("pm", 1.2)
    if b > 0:
        Lb = L[L <= 6 * b + 1e-9]
        ax.plot(Lb, 0.11 * Lb ** 2, color=TEAL, lw=3.5)
        _t(ax, 3.3, 3.5, "$\\Delta k = 0$: grows as $L^2$", b, size=19, color=TEAL)


def scaling(fig, t, P, S):
    """Signal vs power on log-log: slope = order."""
    p = np.logspace(0, 1, 50)
    ax = _plot_ax(fig, (0.14, 0.14, 0.8, 0.78), (1, 10), (1, 1000), "laser power (relative)", "signal (relative)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1", "2", "5", "10"])
    ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.minorticks_off()
    for ev, n, col, lab in (("n1", 1, TEAL, "fluorescence, Raman: ×2"), ("n2", 2, AMBER, "SHG, 2-photon: ×4"),
                            ("n3", 3, RED, "THG: ×8")):
        a = P(ev)
        ax.plot(p, p ** n, color=col, lw=3.5, alpha=a)
        _t(ax, 4.2, {1: 2.2, 2: 7.5, 3: 30}[n], lab, a, size=18, color=col)
    ax.plot([2, 2], [1, 1000], color=MUTED, ls="--", lw=1.5, alpha=P("dbl"))
    _t(ax, 2.1, 1.3, "double the power", P("dbl"), size=16, color=MUTED)


# ---------------------------------------------------------------- L14
def pulse_bw(fig, t, P, S):
    """Long pulse narrow spectrum, short pulse wide spectrum."""
    tt = np.linspace(-60, 60, 800)
    ax1 = _plot_ax(fig, (0.08, 0.16, 0.4, 0.74), (-60, 60), (-1.1, 1.2), "time (fs)", None)
    ax1.set_yticks([])
    ax2 = _plot_ax(fig, (0.56, 0.16, 0.4, 0.74), (-120, 120), (0, 1.45), "frequency offset (THz)", None)
    ax2.set_yticks([])
    nu = np.linspace(-120, 120, 600)
    for ev, tau, col, lab in (("long", 20, TEAL, "20 fs"), ("short", 10, RED, "10 fs")):
        a = P(ev)
        if a <= 0:
            continue
        env = np.exp(-4 * np.log(2) * (tt / tau) ** 2)
        ax1.plot(tt, env * np.cos(2 * np.pi * tt / 2.67), color=col, lw=1.6, alpha=0.6 * a)
        ax1.plot(tt, env, color=col, lw=3, alpha=a)
        dnu = 441 / tau
        ax2.plot(nu, np.exp(-4 * np.log(2) * (nu / dnu) ** 2), color=col, lw=3.5, alpha=a)
        _t(ax2, -115, 1.33 if ev == "long" else 1.18, "%s: %.0f THz wide" % (lab, dnu), a, size=18, color=col)
    _t(ax1, -58, 1.08, "$\\tau\\,\\Delta\\nu \\geq 0.441$", 1, size=22)


def modelock(fig, t, P, S, N=9):
    """Sum of N cavity modes: random phases -> noise, locked phases -> one pulse per round trip."""
    x = np.linspace(0, 3, 1500)
    rng = np.random.default_rng(3)
    ph = rng.uniform(0, 2 * np.pi, N)
    ax = _plot_ax(fig, (0.08, 0.16, 0.88, 0.74), (0, 3), (0, 1.35), "time (round trips, $2L/c$)", "intensity")
    ax.set_yticks([])
    k = np.arange(N) - N // 2
    a = P("rand")
    if a > 0:
        f = np.abs(np.exp(1j * (2 * np.pi * np.outer(x, k) + ph)).sum(1)) ** 2 / N ** 2
        ax.plot(x, f, color=MUTED, lw=2, alpha=a)
        _t(ax, 0.05, 1.25, "random phases: noisy, roughly steady", a, size=18, color=MUTED)
    b = P("lock")
    if b > 0:
        f = np.abs(np.exp(1j * 2 * np.pi * np.outer(x, k)).sum(1)) ** 2 / N ** 2
        ax.plot(x, f, color=RED, lw=3, alpha=b)
        _t(ax, 0.05, 1.12, "locked: one pulse per round trip", b, size=18, color=RED)
    c = P("gap")
    if c > 0:
        ax.annotate("", xy=(2, 0.6), xytext=(1, 0.6), arrowprops=dict(arrowstyle="<->", color=INK, lw=2, alpha=c))
        _t(ax, 1.5, 0.64, "$T_{rep} = 2L/c$", c, size=20, ha="center")


def ta_signs(fig, t, P, S):
    """A transient absorption spectrum: bleach and SE negative, ESA positive."""
    w = np.linspace(8000, 22000, 600)
    gsb = -np.exp(-((w - 17600) / 1300) ** 2)
    se = -0.6 * np.exp(-((w - 11000) / 1500) ** 2)
    esa = 0.55 * np.exp(-((w - 20500) / 1100) ** 2) + 0.35 * np.exp(-((w - 14200) / 900) ** 2)
    ax = _plot_ax(fig, (0.12, 0.15, 0.84, 0.78), (8000, 22000), (-1.25, 0.9), "probe wavenumber (cm$^{-1}$)",
                  "$\\Delta A$")
    ax.axhline(0, color=INK, lw=1.4)
    a, b, c = P("gsb"), P("se"), P("esa")
    tot = a * gsb + b * se + c * esa
    ax.plot(w, tot, color=INK, lw=3.5)
    _t(ax, 15600, -1.15, "bleach 17,600", a, size=18, color=TEAL)
    _t(ax, 9000, -0.82, "stimulated\nemission 11,000", b, size=18, color=RED)
    _t(ax, 18500, 0.65, "excited-state or\nproduct absorption", c, size=18, color=AMBER)


def srs_levels(fig, t, P, S):
    """Pump down, Stokes up, the difference is the vibration."""
    ax = _canvas(fig)
    ax.plot([1, 9], [1, 1], color=INK, lw=3)
    ax.plot([1, 9], [2.2, 2.2], color=INK, lw=3)
    _t(ax, 9.1, 0.9, "$v=0$", 1, size=20)
    _t(ax, 9.1, 2.1, "$v=1$", 1, size=20)
    ax.plot([1, 9], [6.2, 6.2], color=MUTED, lw=2, ls="--")
    _t(ax, 9.1, 6.1, "virtual", 1, size=18, color=MUTED)
    a = P("pump")
    _arrow(ax, 3, 1, 3, 6.2, color=TEAL, lw=5, ms=30, alpha=a)
    _t(ax, 1.2, 3.8, "pump\n$\\omega_p$", a, size=21, color=TEAL)
    b = P("stokes")
    _arrow(ax, 5, 6.2, 5, 2.2, color=RED, lw=5, ms=30, alpha=b)
    _t(ax, 5.3, 4.0, "Stokes\n$\\omega_s$", b, size=21, color=RED)
    c = P("vib")
    ax.annotate("", xy=(7.5, 2.2), xytext=(7.5, 1), arrowprops=dict(arrowstyle="<->", color=AMBER, lw=3, alpha=c))
    _t(ax, 7.7, 1.45, "$\\Omega_{vib}=\\omega_p-\\omega_s$", c, size=19, color=INK)
    d = P("swap")
    _t(ax, 0.4, 0.15, "pump loses (SRL), Stokes gains (SRG)", d, size=20, fontweight="bold")


# ---------------------------------------------------------------- L15
def d6bars(fig, t, P, S):
    """1000 small vs 10 big: share by number vs share by light."""
    ax = _plot_ax(fig, (0.12, 0.14, 0.84, 0.78), (0, 5), (0, 105), None, "share (%)")
    ax.set_xticks([1.25, 3.75])
    ax.set_xticklabels(["by number", "by scattered light"], fontsize=19)
    a = P("num")
    ax.bar([0.9], [99.0 * a], 0.6, color=TEAL)
    ax.bar([1.6], [1.0 * a], 0.6, color=RED)
    _t(ax, 0.9, 99 * a + 2, "10 nm\n99%", a, size=17, ha="center", color=TEAL)
    _t(ax, 1.6, 4, "30 nm\n1%", a, size=17, ha="center", color=RED)
    b = P("int", 1.0)
    ax.bar([3.4], [12.1 * b], 0.6, color=TEAL)
    ax.bar([4.1], [87.9 * b], 0.6, color=RED)
    _t(ax, 3.4, 12.1 * b + 2, "12%", b, size=18, ha="center", color=TEAL)
    _t(ax, 4.1, 87.9 * b + 2, "88%", b, size=18, ha="center", color=RED, fontweight="bold")
    _t(ax, 2.2, 60, "each 30 nm\nscatters $3^6$ = 729×", P("int+0.6"), size=18, ha="center")


def dls_decay(fig, t, P, S):
    """g2 - 1 vs lag time for a small and a big particle."""
    tau = np.logspace(-6, -1, 400)
    G = 8.55e3
    ax = _plot_ax(fig, (0.12, 0.15, 0.84, 0.77), (1e-6, 1e-1), (0, 1.3), "lag time $\\tau$", "$g_2-1$")
    ax.set_xscale("log")
    ax.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_xticklabels(["1 µs", "10 µs", "100 µs", "1 ms", "10 ms", "100 ms"])
    ax.minorticks_off()
    for ev, R, col, lab in (("small", 10, TEAL, "10 nm: fast"), ("big", 100, RED, "100 nm: 10× slower")):
        a = P(ev)
        ax.plot(tau, np.exp(-2 * G * (10 / R) * tau), color=col, lw=3.5, alpha=a)
        _t(ax, 1.5e-6 if R == 10 else 7e-4, 0.45 if R == 10 else 0.7, lab, a, size=18, color=col)
    c = P("hot")
    if c > 0:
        ax.plot(tau, np.exp(-2 * G * 1.6 * tau), color=AMBER, lw=2.5, ls="--", alpha=c)
        _t(ax, 1.3e-6, 1.13, "warmer: $k_BT$ up, $\\eta$ down, faster decay, same particle", c, size=16,
           color=AMBER)


def msd(fig, t, P, S):
    """A 2D random walk; MSD grows linearly, displacement as sqrt(t)."""
    rng = np.random.default_rng(7)
    steps = rng.normal(0, 1, (400, 2))
    path = np.cumsum(steps, 0) * 0.12
    ax = _plain(fig, (0.03, 0.05, 0.44, 0.9), (-2.6, 2.6), (-2.6, 2.6), equal=True)
    s = P("walk", 6.0)
    n = max(2, int(400 * s))
    ax.plot(path[:n, 0], path[:n, 1], color=TEAL, lw=1.8)
    ax.plot([path[n - 1, 0]], [path[n - 1, 1]], "o", color=RED, ms=12)
    ax.plot([0], [0], "o", color=INK, ms=8)
    ax2 = _plot_ax(fig, (0.58, 0.15, 0.38, 0.75), (0, 1), (0, 1.1), "$\\tau$", "$\\langle\\Delta r^2\\rangle$")
    ax2.set_xticks([]); ax2.set_yticks([])
    b = P("line")
    x = np.linspace(0, 1, 50)
    ax2.plot(x, x, color=RED, lw=3.5, alpha=b)
    _t(ax2, 0.05, 0.95, "$4D\\tau$ in 2D", b, size=22, color=RED)
    ax2.plot(x, np.sqrt(x) * 0.9, color=MUTED, lw=2.5, ls="--", alpha=P("rms"))
    _t(ax2, 0.55, 0.2, "rms distance\n$\\propto\\sqrt{\\tau}$", P("rms"), size=17, color=MUTED)


# ---------------------------------------------------------------- basics video
def photon_add(fig, t, P, S):
    """Photon energies stack: two omega photons make one 2-omega photon; SFG adds two different ones."""
    ax = _canvas(fig)
    ax.plot([0.6, 4.4], [1, 1], color=INK, lw=3)
    _t(ax, 0.6, 0.3, "SHG", 1, size=22, fontweight="bold")
    c = P("sfg")
    if c > 0:
        ax.plot([5.6, 9.6], [1, 1], color=INK, lw=3, alpha=c)
    _t(ax, 5.6, 0.3, "SFG", c, size=22, fontweight="bold")
    a = P("shg")
    for y0, y1 in ((1, 3.5), (3.5, 6)):
        _arrow(ax, 1.5, y0, 1.5, y1, color=TEAL, lw=5, ms=28, alpha=a)
        ax.plot([0.9, 4.1], [y1, y1], color=MUTED, lw=1.5, ls="--", alpha=a)
    _t(ax, 0.75, 2.0, "$\\omega$", a, size=24, color=TEAL)
    _t(ax, 0.75, 4.5, "$\\omega$", a, size=24, color=TEAL)
    b = P("shgout")
    _arrow(ax, 3.2, 6, 3.2, 1, color=RED, lw=5, ms=28, alpha=b)
    _t(ax, 3.4, 1.8, "$2\\omega$\n$\\lambda/2$", b, size=22, color=RED)
    _arrow(ax, 6.4, 1, 6.4, 5.0, color=TEAL, lw=5, ms=28, alpha=c)
    _arrow(ax, 6.4, 5.0, 6.4, 6.0, color=AMBER, lw=5, ms=22, alpha=c)
    ax.plot([5.8, 9.4], [6.0, 6.0], color=MUTED, lw=1.5, ls="--", alpha=c)
    _t(ax, 6.6, 2.9, "10,000", c, size=17, color=TEAL)
    _t(ax, 6.6, 5.3, "2,500", c, size=17, color=AMBER)
    d = P("sfgout")
    _arrow(ax, 8.0, 6.0, 8.0, 1, color=PURPLE, lw=5, ms=28, alpha=d)
    _t(ax, 8.2, 3.2, "12,500 cm$^{-1}$\n= 800 nm", d, size=18, color=PURPLE)
