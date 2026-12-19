"""Shared definitions of the margin confirmation test (protocol: PREREG.md). CPU only, one thread.

Requires on PYTHONPATH the `src` folder of the public package (modules `chid`, `chreal`), the official
`cascade_hunters` kit, and CASCADE_HUNTERS_DATA pointing to the official data. Off-library IPT runs are read from
the folders given with --offgrid (in-range) and --boundary (out-of-range); no path is built into the code.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import hashlib
from pathlib import Path
import numpy as np
import cascade_hunters as ch
from cascade_hunters.io import data_dir
from cascade_hunters.forward import make_pseudo, nuisance_off, params_for, PROFILES, LEVELS, Grid
from chreal.library import Library, add_run
from chid.posterior import library, log_post, near_matrix, decide, KAPPA

SEED = 20261717            # root of every rendering seed: SeedSequence([SEED, material_index, rep])
BOOT_SEED = 20261718       # material-cluster bootstrap
THRESH = 0.10              # locked: flag an angle call when the relative margin is below this value
TOL = 0.021                # wrong angle call: |theta_hat - theta_true| > 0.02 deg (challenge tolerance, float guard)
BIAS_HALF = 40.0           # mV
WINDOWS = {"w1": (0.0, 15.0), "w2": (16.0, 31.0)}     # gate volts, inclusive; 16 columns each, pixel-disjoint
GATE_LO, GATE_HI = 0.0, 31.0
CONDITIONS = (("clean", 0), ("task", 0), ("task", 1), ("task", 2))   # (condition, rep) blocks, in run order
QMC_NOMINAL = (1.05, 6.0, 0.8)                           # conditional assignment (never treated as measured truth)
PROFILE_ORDER = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")

# index in this list = material_index of the seed. kind: library | offgrid | boundary | qmc
MATERIALS = [
    dict(key="lib_100_60_80", kind="library", src="th1.00_xi10_eps6", truth=(1.00, 6.0, 0.8)),
    dict(key="lib_102_60_80", kind="library", src="th1.02_xi10_eps6", truth=(1.02, 6.0, 0.8)),
    dict(key="lib_102_70_80", kind="library", src="th1.02_xi10_eps7", truth=(1.02, 7.0, 0.8)),
    dict(key="lib_104_60_90", kind="library", src="th1.04_w0.9_xi10_eps6", truth=(1.04, 6.0, 0.9)),
    dict(key="lib_108_50_80", kind="library", src="th1.08_xi10_eps5", truth=(1.08, 5.0, 0.8)),
    dict(key="lib_108_60_80", kind="library", src="th1.08_xi10_eps6", truth=(1.08, 6.0, 0.8)),
    dict(key="lib_110_60_80", kind="library", src="th1.10_xi10_eps6", truth=(1.10, 6.0, 0.8)),
    dict(key="lib_110_80_80", kind="library", src="th1.10_xi10_eps8", truth=(1.10, 8.0, 0.8)),
    dict(key="ipt_101_60_80", kind="offgrid", src="ipt_101_60_80.npz", truth=(1.01, 6.0, 0.8)),
    dict(key="ipt_103_60_80", kind="offgrid", src="ipt_103_60_80.npz", truth=(1.03, 6.0, 0.8)),
    dict(key="ipt_103_70_80", kind="offgrid", src="ipt_103_70_80.npz", truth=(1.03, 7.0, 0.8)),
    dict(key="ipt_105_60_85", kind="offgrid", src="ipt_105_60_85.npz", truth=(1.05, 6.0, 0.85)),
    dict(key="ipt_107_50_80", kind="offgrid", src="ipt_107_50_80.npz", truth=(1.07, 5.0, 0.8)),
    dict(key="ipt_107_60_80", kind="offgrid", src="ipt_107_60_80.npz", truth=(1.07, 6.0, 0.8)),
    dict(key="ipt_109_60_80", kind="offgrid", src="ipt_109_60_80.npz", truth=(1.09, 6.0, 0.8)),
    dict(key="ipt_109_80_80", kind="offgrid", src="ipt_109_80_80.npz", truth=(1.09, 8.0, 0.8)),
    dict(key="ipt_096_60_80", kind="boundary", src="ipt_096_60_80.npz", truth=(0.96, 6.0, 0.8)),
    dict(key="ipt_098_60_80", kind="boundary", src="ipt_098_60_80.npz", truth=(0.98, 6.0, 0.8)),
    dict(key="ipt_112_60_80", kind="boundary", src="ipt_112_60_80.npz", truth=(1.12, 6.0, 0.8)),
    dict(key="ipt_114_60_80", kind="boundary", src="ipt_114_60_80.npz", truth=(1.14, 6.0, 0.8)),
    dict(key="qmc_plot2", kind="qmc", src="cascade_plot_2/aw_tot.dat", truth=QMC_NOMINAL),
    dict(key="qmc_plot3_strain", kind="qmc", src="cascade_plot_3/aw_tot.dat", truth=QMC_NOMINAL),
    dict(key="qmc_plot6_46K", kind="qmc", src="cascade_plot_6/Aw_tot.dat", truth=QMC_NOMINAL),
]
# group -> (material keys, leave-own-material-out?)
GROUPS = {
    "L": ([m["key"] for m in MATERIALS if m["kind"] == "library"], False),    # truth in the library
    "M": ([m["key"] for m in MATERIALS if m["kind"] == "library"], True),     # same maps, truth removed from the library
    "U": ([m["key"] for m in MATERIALS if m["kind"] == "offgrid"], False),    # unseen IPT, angle between grid nodes
    "O": ([m["key"] for m in MATERIALS if m["kind"] == "boundary"], False),   # unseen IPT, angle outside the grid range
    "Q": ([m["key"] for m in MATERIALS if m["kind"] == "qmc"], False),        # CT-QMC (plot 2 matched; 3 and 6 auxiliary)
}
MAT_INDEX = {m["key"]: i for i, m in enumerate(MATERIALS)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def axes():
    """Official pseudo-experiment axes: bias (188 samples, mV) and the gate columns 0..31 V (32 samples, 1 V step)."""
    ref = ch.load_pseudo(ch.pseudo_ids("dev")[0], "dev")
    v = np.asarray(ref["bias"], float)
    g = np.asarray(ref["gate"], float)
    g = g[(g >= GATE_LO - 1e-6) & (g <= GATE_HI + 1e-6)]
    assert len(v) == 188 and len(g) == 32 and np.allclose(np.diff(g), 1.0)
    return v, g


def load_qmc_sorted(rel):
    """CT-QMC table (occupation = nu + 12, energy [meV], A_total), rows sorted by (occupation, energy)."""
    d = np.loadtxt(data_dir() / "theory/qmc" / rel)
    occ = np.unique(d[:, 0]); w = np.unique(d[:, 1])
    assert d.shape[0] == len(occ) * len(w), "CT-QMC file is not a full occupation x energy grid"
    d = d[np.lexsort((d[:, 1], d[:, 0]))]
    assert np.array_equal(d[:, 0], np.repeat(occ, len(w))) and np.array_equal(d[:, 1], np.tile(w, len(occ)))
    assert np.allclose(np.diff(w), w[1] - w[0])
    return occ - 12.0, w, d[:, 2].reshape(len(occ), len(w))


def cascade_of(mat, offgrid=None, boundary=None):
    """Official TheoryCascade of a material carrying the TOTAL local weight (Af := Af + Ac, Ac := 0)."""
    if mat["kind"] == "library":
        lib = Library(names=[mat["src"]]); assert len(lib) == 1
        k = 0
    elif mat["kind"] in ("offgrid", "boundary"):
        folder = offgrid if mat["kind"] == "offgrid" else boundary
        if folder is None:
            raise SystemExit(f"--{mat['kind']} DIR is required for {mat['key']}")
        lib = Library(names=[])
        k = add_run(lib, Path(folder) / mat["src"], mat["key"], *mat["truth"])
    else:
        nu, w, A = load_qmc_sorted(mat["src"])
        lib = Library(names=[])
        k = lib.add(mat["key"], nu, w, A, np.zeros_like(A), kind="ct-qmc", mirrored=True)
    it = lib.items[k]
    it["Af"] = np.asarray(it["Af"], float) + np.asarray(it["Ac"], float)
    it["Ac"] = np.zeros_like(it["Af"])
    return lib.cascade(k)


def render(cascade, cond, material_index, rep, v, g):
    """didv (188, 32), instrument parameters, glitch columns, true filling of each column.

    clean: the noiseless settings of the exploratory control (11.6 K, 1 mV modulation, total weight, nominal gate).
    task : the official hard / mixed recipe (params_for + make_pseudo, jitter 0.7-1.3, noise on) with one change,
           r_cf := 1 (total weight), so that IPT and CT-QMC truths share the projection.
    """
    if cond == "clean":
        p = nuisance_off()
        p.update(T_exp=11.6, V_mod=1.0, sigma_E=0.0, dE0=0.0, gamma_tip=0.0, r_cf=1.0, sigma_nu=0.0, c_nl=0.0,
                 V_set=-75.0, I_set=-0.55, V_cnp=0.0, dV_per_nu=9.5, kappa=0.0, c1=0.0, c2=0.0)
        B = make_pseudo(cascade, p, Grid(v, g), np.random.default_rng(42), max_nu_gap=0.151, clip_gate=False, noise=False)
    elif cond == "task":
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(material_index), int(rep)]))
        p = params_for(PROFILES["mixed"], LEVELS["hard"], rng, jitter=(0.7, 1.3))
        p["r_cf"] = 1.0
        B = make_pseudo(cascade, p, Grid(v, g), rng, max_nu_gap=0.151)
    else:
        raise ValueError(cond)
    Z = np.asarray(B["didv"], float)
    assert Z.shape == (len(v), len(g)), "a gate column was clipped"
    return Z, {k: float(x) for k, x in p.items()}, list(B["truth"]["glitch_columns"]), np.asarray(B["truth"]["nu_true"], float)


def window_masks(v, g):
    mb = np.abs(v) <= BIAS_HALF + 1e-6
    return {name: (mb, (g >= lo - 1e-6) & (g <= hi + 1e-6)) for name, (lo, hi) in WINDOWS.items()}


_LIB = {}


def lib_labels():
    if not _LIB:
        names, P = library()
        _LIB.update(names=names, P=P)
    return _LIB["names"], _LIB["P"]


def statistics(chi2_tab, npix, truth_theta):
    """All decision statistics from the (n_names, 4) chi^2 table (NaN rows = members removed from the library)."""
    names, P = lib_labels()
    T = np.asarray(chi2_tab, float)
    present = np.isfinite(T).all(1)
    c = np.where(present, T.min(1), np.inf)
    k = int(np.argmin(c))
    th = P[:, 0]
    other = np.flatnonzero(present & (np.abs(th - th[k]) > 1e-9))
    j = int(other[np.argmin(c[other])])
    margin = float((c[j] - c[k]) / c[k])
    # the entry's own confidence (tempered posterior, frozen kappa) over the members that are present
    idx = np.flatnonzero(present)
    sub = [names[i] for i in idx]
    chi2 = {names[i]: {q: float(T[i, a]) for a, q in enumerate(PROFILE_ORDER)} for i in idx}
    lp = log_post(chi2, sub, npix, KAPPA)
    cands, near, exact = near_matrix(P[idx])
    pred, pnear, _ = decide(lp, P[idx], cands, near, exact, "near")
    return dict(best=names[k], theta_hat=float(th[k]), eps_hat=float(P[k, 1]), w_hat=float(P[k, 2]),
                second=names[j], theta_second=float(th[j]), chi2_best=float(c[k]), chi2_second=float(c[j]),
                margin=margin, loss_pp=float(c[k] / npix), npix=int(npix),
                abs_err=float(abs(th[k] - truth_theta)), wrong=bool(abs(th[k] - truth_theta) > TOL),
                edge=bool(th[k] < 1.00 + 1e-9 or th[k] > 1.10 - 1e-9),
                p_near=float(pnear), pred_theta=float(pred[0]))


def fit_window(fitter, Z, v, g, exclude=None):
    """chi^2 table (86, 4) of the frozen hard fitter on one window; `exclude` removes one member before fitting."""
    names, _ = lib_labels()
    full = list(fitter.names)
    try:
        if exclude is not None:
            assert exclude in full
            fitter.names = [n for n in full if n != exclude]
        r = fitter.run(Z, v, g)
    finally:
        fitter.names = full
    T = np.full((len(names), 4), np.nan)
    for i, n in enumerate(names):
        if n in r["chi2"]:
            T[i] = [r["chi2"][n][q] for q in PROFILE_ORDER]
    return T, int(r["npix"])
