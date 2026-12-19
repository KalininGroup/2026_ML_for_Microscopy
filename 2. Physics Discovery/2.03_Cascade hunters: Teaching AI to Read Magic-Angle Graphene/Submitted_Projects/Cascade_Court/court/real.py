"""Real STM cascades: blind fits and the tests of where the theory fails.

Every panel is put in the frame of the pseudo-experiments: its gate axis becomes g' = 9.5 V x nu_nominal, with
nu_nominal from the panel's own published gate-to-filling calibration, so the same gate-map hypotheses (offset,
lever arm, non-linearity) apply. Real maps need wider nuisance ranges than the pseudo-experiments: tip-induced
gating and bias offsets of several meV are common in STM (Xie et al., Nature 572, 101 (2019)).

The twist angle the authors report is never an input; it is read only after the fit, for the comparison.
"""
import numpy as np
from cascade_hunters.io import load_experiment, gate_to_nu
from .match import frange, DV

REAL = dict(
    V_cnp=frange(-3.0, 3.0, 0.2),            # V in g' units (0.2 V = 0.021 nu): +-0.32 nu offset
    rel=frange(-0.12, 0.12, 0.01),           # +-12 % lever arm
    c_nl=frange(-0.2, 0.2, 0.04),            # V per nu^2 in g' units
    dE0=frange(-6.0, 6.0, 0.6),              # meV bias offset
    gamma=frange(-4.0, 4.0, 0.4),            # meV per nu tip gating
    shifts=frange(-22.2, 22.2, 0.3),         # mV
)

# (dataset, panel, short label). AA-site cascade maps first; Choi 2021 is an AB-site map (more c weight).
PANELS = [
    ("wong2020", "fig1c_low_res", "Wong 2020, Fig. 1c (AA site, full filling range)"),
    ("oh2021", "fig1c", "Oh 2021, Fig. 1c (AA site)"),
    ("wong2020", "fig1c_high_res", "Wong 2020, Fig. 1c high-res (AA site, hole side)"),
    ("choi2021natphys", "fig4a", "Choi 2021, Fig. 4a (AB site)"),
]


def load_panel(dataset, panel, nu_lim=3.75, dnu_bin=0.05, emax=60.0, edge=2.0):
    """Measured map in the pseudo-experiment frame: bias (mV), g' (V), didv (n_bias, J), nominal filling per column.

    Columns outside |nu_nominal| <= nu_lim are dropped; dense gate sweeps are averaged into bins of dnu_bin."""
    e = load_experiment(dataset, panel)
    pm = e["panel_meta"]
    bias = np.asarray(e["bias"], float)
    nu = gate_to_nu(np.asarray(e["gate"], float), pm)
    didv = np.asarray(e["didv"], float)
    keep = np.abs(nu) <= nu_lim
    nu, didv = nu[keep], didv[:, keep]
    step = np.median(np.diff(nu)) if len(nu) > 1 else dnu_bin
    if step < dnu_bin * 0.75:                                     # dense sweep: average into bins
        edges = np.arange(-nu_lim, nu_lim + 1e-9, dnu_bin)
        centres, cols = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            s = (nu >= a) & (nu < b)
            if s.any():
                centres.append(nu[s].mean()); cols.append(np.nanmean(didv[:, s], 1))
        nu, didv = np.array(centres), np.stack(cols, 1)
    E = min(emax, np.abs(bias).max() - edge)
    return dict(dataset=dataset, panel=panel, bias=bias, nu_nominal=nu, gate=DV * nu, didv=didv, emax=E,
                meta=e["meta"], panel_meta=pm)


def compare_grid(emax, step=0.8):
    """Compared bias points: multiples of 0.1 mV, symmetric, |V| <= emax."""
    n = int(np.floor(emax / step))
    return np.round(step * np.arange(-n, n + 1), 1)


# ---------------------------------------------------------------------------- analysis of one fitted panel
from cascade_hunters._pseudoexp import Grid, make_pseudo, nuisance_off
from .library import VARIANTS
from .match import prep, nearest_rows

# Instrument noise of the organisers' model at level x1, calibrated by them on Wong et al. 2020 ([W] in
# cascade_hunters._pseudoexp.DEFAULT_PRIOR, FAMILIES of _pseudo_set). Used for posterior-predictive replicates.
NOISE_W = dict(noise_white=0.035, noise_floor=0.012, noise_pink=0.01, col_jitter=0.05, p_glitch=0.02)


def best_template(bank, ci, info):
    """Template columns (nV, J) of the best hypothesis of cascade ci."""
    return bank.template(ci, info["variant"], info["rows"], info["shifts"])


def column_rho(M, Tc):
    return np.clip((M * Tc).sum(0), 0.0, 0.9995)


def replicate_params(info):
    v = next(x for x in VARIANTS if x["name"] == info["variant"])
    p = nuisance_off()
    p.update(V_cnp=info["V_cnp"], dV_per_nu=info["dV"], c_nl=info["c_nl"], dE0=info["dE0"],
             gamma_tip=info["gamma"], T_exp=v["T_exp"], V_mod=v["V_mod"], sigma_E=v["sigma_E"],
             r_cf=v["r_cf"], sigma_nu=v["sigma_nu"], **NOISE_W)
    return p


def ppc(bank, ci, info, panel, n_rep=40, seed=0):
    """Posterior-predictive replicates of the fitted model through the organisers' forward model.

    Returns per-column misfit 1 - rho^2 of the replicates (n_rep, J) and their residual maps (n_rep, nV, J),
    evaluated at the fitted hypothesis, like the data."""
    rng = np.random.default_rng(seed)
    Tc = best_template(bank, ci, info)
    p = replicate_params(info)
    grid = Grid(panel["bias"], panel["gate"])
    mis, res = [], []
    for k in range(n_rep):
        pe = make_pseudo(bank.casc[ci], p, grid, rng, max_nu_gap=0.31, clip_gate=False)
        Mr = prep(pe["didv"], pe["bias"], bank.V, getattr(bank, "highpass", None))
        rho = column_rho(Mr, Tc)
        mis.append(1 - rho ** 2)
        res.append(Mr - rho[None, :] * Tc)
    return np.array(mis), np.array(res)


def energy_profile(R, V, shifts, sel, edges):
    """Mean residual against theory energy E = V - shift, over the columns in sel (bins: edges, meV)."""
    E = V[:, None] - np.asarray(shifts)[None, :]
    Rs, Es = R[:, sel], E[:, sel]
    idx = np.digitize(Es.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    s = np.bincount(idx[ok], weights=Rs.ravel()[ok], minlength=len(edges) - 1)
    n = np.bincount(idx[ok], minlength=len(edges) - 1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


# ---------------------------------------------------------------------------- Task 1: cascade features
from scipy.ndimage import gaussian_filter1d
from cascade_hunters.features import ridge, windows, resets
from .library import render_rows, FINE


def theory_frame_data(panel, shifts, E):
    """Measured columns (smoothed 1 meV) put on the theory's energy axis E = V - shift_j, scaled to unit maximum."""
    b = np.asarray(panel["bias"], float)
    o = np.argsort(b)
    X = gaussian_filter1d(np.asarray(panel["didv"], float)[o], 1.0 / np.median(np.diff(b[o])), axis=0)
    out = np.stack([np.interp(E + s, b[o], X[:, j]) for j, s in enumerate(shifts)], 1)
    return out / (np.nanmax(np.abs(out), 0, keepdims=True) + 1e-12)


def theory_frame_model(cascade, variant_name, nu_cols, E):
    """Theory A(E, nu) at the fitted filling of every column, with the fitted resolution variant."""
    v = next(x for x in VARIANTS if x["name"] == variant_name)
    rows = render_rows(cascade, v, E)
    idx = nearest_rows(np.asarray(cascade.nu, float), np.asarray(nu_cols, float))
    out = rows[idx].T
    return out / (np.nanmax(np.abs(out), 0, keepdims=True) + 1e-12)


def cascade_features(M, E, nu, emax=30.0, tol=4.0, jump=8.0):
    """Ridge energy per filling, pinned windows (ridge within tol of E_F) and resets (ridge jumps > jump)."""
    r = ridge(M, E, emax=emax, smooth=1.0)
    pin = np.abs(r) <= tol
    return dict(ridge=r.tolist(), pinned=pin.tolist(), windows=[list(map(float, w)) for w in windows(pin, nu)],
                resets=[float(x) for x in resets(M, E, nu, jump=jump, emax=emax)],
                pinned_fraction=dict(hole=float(pin[np.asarray(nu) < 0].mean()) if (np.asarray(nu) < 0).any() else None,
                                     elec=float(pin[np.asarray(nu) > 0].mean()) if (np.asarray(nu) > 0).any() else None))
