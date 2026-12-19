"""Task 3, shared pieces: loaders for the QMC reference and the real maps, one common 'view' of a cascade (same blur, same normalisation,
same filling step for theory, QMC and experiment) and the cascade features measured on that view. Used by t3_bias.py, t3_features.py, t3_twist.py.
Maps here are (n_energy, n_filling), as in the kit's features.py."""
import json, pathlib
import numpy as np
from scipy.ndimage import gaussian_filter1d, gaussian_filter
import cascade_hunters as ch
from cascade_hunters.io import data_dir, theory_index, load_theory
from cascade_hunters._pseudoexp import broaden, TheoryCascade

OUT = pathlib.Path(__file__).resolve().parent / "results"
QMC_TRUE = dict(theta=1.05, eps=6.0, w0w1=0.8)   # Rai et al. PRX 14, 031045: THF model of Song and Bernevig, U = 57.95 meV, gate distance 10 nm; inferred, the dataset does not state them
E = np.arange(-75., 75.1, 1.)                     # common bias axis (mV)
NU = np.round(np.arange(-3.9, 3.91, .1), 2)       # common filling axis: the step of the IPT grid


def load_qmc(k=2):
    """QMC reference k (2: THF, no strain, 11.6 K; 3: THF, 0.15 % strain, relaxed; 6: 46.4 K) -> w (meV), nu, A (n_nu, n_w), total local spectral function."""
    f = {2: "cascade_plot_2/aw_tot.dat", 3: "cascade_plot_3/aw_tot.dat", 6: "cascade_plot_6/Aw_tot.dat"}[k]
    a = np.loadtxt(data_dir() / "theory/qmc" / f); occ, i = np.unique(a[:, 0], return_inverse=True); w = np.unique(a[:, 1]); n = len(w)
    A = np.zeros((len(occ), n)); A[i, np.searchsorted(w, a[:, 1])] = a[:, 2]
    return w, occ - 12, A


def qmc_cascade(k=2, step=.1):
    """The QMC reference as a kit TheoryCascade on a filling grid of the given step (nearest computed filling), so that the kit's generator and our fit can read it.
    All the weight is put in 'Af' and 'Ac' is zero: the file has only the total."""
    w, nu, A = load_qmc(k); g = np.round(np.arange(np.ceil(nu[0] / step) * step, nu[-1] + 1e-9, step), 3); i = np.abs(nu[None] - g[:, None]).argmin(1)
    W = np.arange(-250., 250.01, .25); A = np.array([np.interp(W, w, a) for a in A[i]])
    return TheoryCascade(W, g, A, np.zeros_like(A), dict(name=f"qmc{k}", solver="CT-QMC", err=float(abs(nu[i] - g).max())))


def view(c, r_cf=.1, blur=(6., 1.4, 1.), nu=NU, e=E):
    """Theory cascade -> map (n_E, n_nu) on the common axes, blurred as a 6 K STM with 1 mV rms lock-in would."""
    L = broaden(c.Af + r_cf * c.Ac, c.w, *blur); i = np.abs(c.nu[None] - nu[:, None]).argmin(1); ok = abs(c.nu[i] - nu) < .051
    M = np.array([np.interp(e, c.w, L[j]) for j in i]).T; M[:, ~ok] = np.nan
    return M


def real_view(ds, pan, nu=NU, e=E, dnu=0.):
    """Real map on the common axes with the authors' gate-to-filling calibration (filling, not twist angle). dnu shifts the calibration, for the error budget."""
    x = ch.load_experiment(ds, pan); g = x["panel_meta"]["gate_to_filling"]; D, V, G = x["didv"].astype(float), x["bias"], (x["gate"] - g["V_g_cnp"]) / g["V_per_nu"] + dnu
    s = max(abs(np.diff(V)).mean(), e[1] - e[0]) / 2 + .01; M = np.full((len(e), len(G)), np.nan)
    for j, b in enumerate(e):
        k = abs(V - b) <= s
        if k.any(): M[j] = D[k].mean(0)
    h = max(.05, np.diff(G).mean() * .51); out = np.full((len(e), len(nu)), np.nan)
    for j, n in enumerate(nu):
        k = abs(G - n) <= h
        if k.any(): out[:, j] = M[:, k].mean(1)
    return out


def norm(M, e=E, emax=35.):
    """Each filling column divided by its mean within emax: removes the setpoint effect."""
    return M / np.nanmean(M[abs(e) <= emax], 0, keepdims=True)


# ----------------------------------------------------------------------------- features
SECTORS = (0, 1, 2)                                # between integer fillings k and k+1
NAMES = ["gap0"] + [f"{a}{k}" for k in SECTORS for a in ("onset", "reset", "contrast")] + [f"branch{k}" for k in (1, 2, 3)]
UNIT = {"gap0": "meV", "onset": "filling", "reset": "filling", "contrast": "", "branch": "meV"}
GROUP = {n: ("windows" if n[:5] in ("onset", "reset") else "contrast" if n.startswith("contrast") else "branches") for n in NAMES}


def _cross(x, y, level, i, step, stop):
    """Walk from index i towards index stop until y falls below level; linear interpolation of the crossing."""
    j = i
    while j != stop and y[j + step] >= level: j += step
    if j == stop: return x[j]
    return x[j] + (x[j + step] - x[j]) * (y[j] - level) / (y[j] - y[j + step])


def _peak(e, s, lo, hi):
    """Energy of the strongest interior maximum of spectrum s within [lo, hi] (parabolic refinement); nan if the maximum sits on the border."""
    k = np.where((e >= lo) & (e <= hi))[0]; i = k[np.argmax(s[k])]
    if i in (k[0], k[-1]) or i in (0, len(e) - 1): return np.nan
    a, b, c = s[i - 1], s[i], s[i + 1]; d = a - 2 * b + c
    return e[i] + (.5 * (a - c) / d if d < 0 else 0) * (e[1] - e[0])


def features(M, nu=NU, e=E, side=+1, zw=4., sm=1.5, emax=40.):
    """Cascade features of one side of a map (n_E, n_nu). side=-1 mirrors holes onto electrons (nu -> -nu, E -> -E), so both sides read alike.
    gap0      half the distance between the two peaks that flank the gap at nu = 0 (meV): a branch energy
    The zero-bias conductance Z(nu) is the mean within zw meV of E_F; its minima are searched within 0.45 of every integer. In the sector between minima k and k+1:
    onset_k   filling, minus k, at which Z rises through half height (between minimum k and the maximum): the peak arrives at E_F
    reset_k   filling, minus (k+1), at which Z falls through half height (between the maximum and minimum k+1): the peak leaves E_F. Negative = before the integer.
              reset - onset + 1 = width of the pinned window
    contrast_k (max - min) / (max + min) of Z at the reset that closes the sector: 1 = full reset, 0 = no reset
    branch_k  energy of the detached peak at filling k + 0.2, searched at 6..emax meV below E_F (meV, negative)."""
    if side < 0: M, nu = M[::-1, ::-1], -nu[::-1]
    k = (nu > -.25) & (nu <= 3.95); M, nu = M[:, k], nu[k]; ke = abs(e) <= emax; M, e = M[ke], e[ke]
    bad = ~np.isfinite(M).all(0)
    if bad.mean() > .2: return np.full(len(NAMES), np.nan)                                              # this side was not measured
    if bad.any() and (~bad).sum() > 5: M = np.array([np.interp(nu, nu[~bad], r[~bad]) for r in M])      # theory points that did not converge
    N = M / M[abs(e) <= 35].mean(0, keepdims=True); S = gaussian_filter1d(N, sm / (e[1] - e[0]), axis=0)
    f = np.linspace(-.2, 3.9, 411); z = np.interp(f, nu, gaussian_filter1d(N[abs(e) <= zw].mean(0), .35)); col = lambda x: np.array([np.interp(x, nu, r) for r in S])
    out = {}; s0 = col(0.); out["gap0"] = (_peak(e, s0, 3, emax) - _peak(e, s0, -emax, -3)) / 2
    mins = [np.argmin(np.where(abs(f - n) <= .45, z, np.inf)) for n in (0, 1, 2, 3)]
    for s in SECTORS:
        a, b = mins[s], mins[s + 1]; i = a + np.argmax(z[a:b + 1])
        out[f"onset{s}"] = _cross(f, z, (z[i] + z[a]) / 2, i, -1, a) - s; out[f"reset{s}"] = _cross(f, z, (z[i] + z[b]) / 2, i, +1, b) - (s + 1); out[f"contrast{s}"] = (z[i] - z[b]) / (z[i] + z[b])
    for n in (1, 2, 3): out[f"branch{n}"] = _peak(e, (col(n + .1) + col(n + .2) + col(n + .3)) / 3, -emax, -6)
    return np.array([out[n] for n in NAMES])


FLOOR = {"gap": 1., "onset": .03, "reset": .03, "contrast": .03, "branch": 1.}     # resolution of the common axes (0.1 in filling, 1 mV)
def floor(): return np.array([FLOOR[n.rstrip("0123")] for n in NAMES])


def with_error(maps, **kw):
    """Features of several equivalent views of one object (list of (M, kwargs)) -> central value (first view) and error: spread of the views, not below the grid resolution."""
    F = np.array([features(M, **{**kw, **k}) for M, k in maps]); s = np.nanstd(F, 0)
    return F[0], np.sqrt(np.nan_to_num(s) ** 2 + floor() ** 2), np.isfinite(F).mean(0)


VIEWS = [dict(), dict(blur=(2., 1., .5)), dict(blur=(6., 1.4, 3.)), dict(r_cf=.5), dict(r_cf=.0)]     # instrument settings we do not know: part of the theory's error
ZW = [dict(), dict(zw=3.), dict(zw=6.), dict(sm=2.5)]                                                  # analysis choices


def theory_features(c, side=+1):
    return with_error([(view(c, **v), {}) for v in VIEWS] + [(view(c), z) for z in ZW[1:]], side=side)


def real_features(ds, pan, side):
    """Error of a real map: analysis choices and +-0.05 in the filling calibration (the reading accuracy that meta.json states for Wong)."""
    return with_error([(real_view(ds, pan), z) for z in ZW] + [(real_view(ds, pan, dnu=d), {}) for d in (-.05, .05)], side=side)
