"""Blind fit of a real (or synthetic) panel: field-of-view selection, nuisance search, block bootstrap, estimates.

Configuration is fixed in CONFIG (pre-registered in results/real/PREREG_REAL.md before any real panel was fitted).
"""
import numpy as np
from .engine import Search, fit_maps, decode
from .panels import nominal_nu

CONFIG = dict(
    emax=60.0,              # meV: |bias| window (panels with a narrower range use all of it)
    nu_max=3.5,             # columns with |nominal filling| <= nu_max (inside every library cascade)
    poly_deg=1,             # per-column background: offset + slope
    sigma_E=(0.0, 1.0, 2.0, 4.0), r_cf=(0.0, 0.15, 0.3),
    dE0=(-3.0, 3.0, 0.5), gamma=(-1.0, 1.0, 0.25),          # start, stop, step  [meV], [meV per nu]
    dVcnp=(-2.0, 2.0, 0.25), dV_rel=(-0.08, 0.08, 0.01),    # V around the published V_cnp; relative lever arm
    topk=32, block_nu=0.25, n_boot=2000, seed=20261217,
)


def _grid(t):
    a, b, s = t
    return np.round(np.arange(a, b + 0.5 * s, s), 6)


NU_FILTERS = {                                   # feature-ablation subsets of the filling axis
    "all": lambda nu: np.ones(len(nu), bool),
    "near-integer": lambda nu: np.abs(nu - np.round(nu)) <= 0.25,        # resets
    "mid-filling": lambda nu: np.abs(nu - np.round(nu)) > 0.25,          # pinned windows
    "hole": lambda nu: nu < 0, "electron": lambda nu: nu > 0,
}


def select(p, cfg=CONFIG, nu_lo=None, nu_hi=None, e_lo=0.0, e_hi=None, nu_filter="all"):
    """Field of view used in the fit: (bias, gate, X (n_bias, n_col), nominal nu of the kept columns)."""
    nu = nominal_nu(p)
    lo = -cfg["nu_max"] if nu_lo is None else max(nu_lo, -cfg["nu_max"])
    hi = cfg["nu_max"] if nu_hi is None else min(nu_hi, cfg["nu_max"])
    cs = (nu >= lo - 1e-9) & (nu <= hi + 1e-9) & NU_FILTERS[nu_filter](nu)
    e_hi = cfg["emax"] if e_hi is None else e_hi
    bs = (np.abs(p["bias"]) <= e_hi + 1e-6) & (np.abs(p["bias"]) >= e_lo - 1e-6)
    return p["bias"][bs], p["gate"][cs], p["didv"][np.ix_(bs, cs)], nu[cs]


def make_search(p, bias, gate, cfg=CONFIG, fixed_calibration=False):
    kw = dict(sigma_E=cfg["sigma_E"], r_cf=cfg["r_cf"], dE0=_grid(cfg["dE0"]), gamma=_grid(cfg["gamma"]),
              dVcnp=_grid(cfg["dVcnp"]), dV_rel=_grid(cfg["dV_rel"]), poly_deg=cfg["poly_deg"])
    if fixed_calibration:                       # control: published gate map and zero energy shifts
        kw.update(dE0=np.array([0.0]), gamma=np.array([0.0]), dVcnp=np.array([0.0]), dV_rel=np.array([0.0]))
    return Search(bias, gate, p["V_cnp"], p["dV"], p["T_K"], p["V_mod"], **kw)


def blocks(nu_cols, block_nu):
    """Contiguous filling blocks for the block bootstrap: integer block label per column."""
    b = np.floor((nu_cols - nu_cols.min()) / block_nu + 1e-9).astype(int)
    _, lab = np.unique(b, return_inverse=True)
    return lab


def bootstrap(tk_col, lab, n_boot, seed, col_mask=None):
    """Selection frequency of every cascade when filling blocks are resampled with replacement.

    tk_col (n_cas, K, n_col): per-column misfit of the K best nuisance configurations of each cascade; in every
    resample each cascade may re-select its nuisance configuration among those K. Returns (freq (n_cas,), winners).
    """
    n_cas, K, n_col = tk_col.shape
    w = np.ones(n_col) if col_mask is None else np.asarray(col_mask, float)
    nb = lab.max() + 1
    onehot = np.zeros((nb, n_col)); onehot[lab, np.arange(n_col)] = w
    Sb = np.einsum("bj,ckj->ckb", onehot, tk_col.astype(float))               # block sums
    live = np.where(onehot.sum(1) > 0)[0]
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, nb))
    draw = rng.choice(live, size=(n_boot, len(live)))
    np.add.at(counts, (np.arange(n_boot)[:, None], draw), 1.0)
    tot = np.einsum("rb,ckb->rck", counts, Sb).min(axis=2)                     # (n_boot, n_cas)
    win = tot.argmin(axis=1)
    return np.bincount(win, minlength=n_cas) / n_boot, win


def summarise(labels, freq, total):
    """Point estimates from selection frequencies (labels (n, 3): theta, eps, w0w1) and the plain best match."""
    mean = freq @ labels
    sd = np.sqrt(np.maximum(freq @ (labels - mean) ** 2, 0.0))
    k = int(np.argmin(total))
    return dict(mean=mean.tolist(), sd_boot=sd.tolist(), best_index=k, best=labels[k].tolist(),
                best_misfit=float(total[k]), mode_index=int(np.argmax(freq)), mode_freq=float(freq.max()))


def estimate(tk_col, labels, lab, n_boot, seed, exclude=None):
    """Bootstrap-mean and best-match estimates from top-k per-column misfits (n_cas, K, n_col); `exclude` drops
    one cascade (leave-one-cascade-out)."""
    keep = np.ones(len(labels), bool)
    if exclude is not None:
        keep[exclude] = False
    freq, _ = bootstrap(tk_col[keep], lab, n_boot, seed)
    total = tk_col[keep][:, 0].mean(1)
    s = summarise(labels[keep], freq, total)
    return dict(mean=s["mean"], sd_boot=s["sd_boot"], best=s["best"], best_misfit=s["best_misfit"])


def fit_panel(lib, p, cfg=CONFIG, devices=(0, 1, 2, 3), dtype=None, items=None, fixed_calibration=False, **sel):
    """One blind fit: returns dict with per-cascade totals, bootstrap frequencies, estimates and best nuisances."""
    bias, gate, X, nu = select(p, cfg, **sel)
    S = make_search(p, bias, gate, cfg, fixed_calibration)
    r = fit_maps(lib, S, X, devices=devices, dtype=dtype, topk=cfg["topk"], items=items)
    total = r["tk_tot"][:, 0, 0]
    lab = blocks(nu, cfg["block_nu"])
    freq, _ = bootstrap(r["tk_col"][:, 0], lab, cfg["n_boot"], cfg["seed"])
    labels = lib.labels()[r["items"]]
    out = summarise(labels, freq, total)
    k = out["best_index"]
    out.update(total=total, freq=freq, nuisance=decode(S, r["tk_cfg"][k, 0, 0]), n_col=len(gate), n_bias=len(bias),
               nu_range=[float(nu.min()), float(nu.max())], bias_range=[float(bias.min()), float(bias.max())],
               col_best=r["tk_col"][k, 0, 0], tk_col=r["tk_col"][:, 0], nu_cols=nu, blocks=lab, search=S.describe(),
               timing=r["timing"], cfg_all=r["tk_cfg"][:, 0, 0])
    return out
