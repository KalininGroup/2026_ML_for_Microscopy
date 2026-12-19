"""Task 1: cascade features on measured and theoretical maps, solver bias, off-grid checks, scan registration.

Everything here is blind to the measured twist angles (spectra + calibration only) and model-free on the
experimental side. Units: energies meV (bias mV), fillings in electrons per moire cell (nu), gate in V.

    python scripts/real_features.py            # -> results/real/features.json  (CPU, about a minute)
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chreal.panels import PANELS, PAIRS, load_panel, nominal_nu
from chreal.library import Library, load_qmc, load_run_npz, mirror
from chreal.features import extract, theory_map
from chreal.engine import poly_basis

OUT = Path("results/real"); OFF = OUT / "offgrid"
RES = {"native": (0.0, 0.0), "wong-like (6 K, 1.41 mV)": (6.0, 1.414), "oh-like (0.25 K, 0.71 mV)": (0.25, 0.707)}
VARIANTS = [dict(tol=t, smooth=s) for t in (3.0, 4.0, 5.0) for s in (1.0, 1.5, 2.0)]
lib = Library(wcrop=110.0)
by = {(it["theta"], it["eps"], it["w0w1"]): it for it in lib.items}


def run_item(path, total_only=False):
    nu, w, Af, Ac = load_run_npz(path)
    Af = np.array([np.interp(lib.w, w, a) for a in Af]); Ac = np.array([np.interp(lib.w, w, a) for a in Ac])
    nu, (Af, Ac) = mirror(nu, [Af, Ac])
    return dict(nu=nu, Af=Af, Ac=Ac)


def qmc_item():
    nu, w, A = load_qmc()
    A = np.array([np.interp(lib.w, w, a) for a in A])
    return dict(nu=nu, Af=A, Ac=np.zeros_like(A))


def interp_items(items, weights):
    """Linear interpolation of grid cascades on their common fillings. NOT a solver run."""
    common = sorted(set.intersection(*[set(np.round(it["nu"], 3)) for it in items]))
    idx = [[int(np.argmin(np.abs(it["nu"] - n))) for n in common] for it in items]
    return dict(nu=np.array(common), Af=sum(w * it["Af"][i] for w, it, i in zip(weights, items, idx)),
                Ac=sum(w * it["Ac"][i] for w, it, i in zip(weights, items, idx)))


def feats(item, total, res, emax=60.0, **kw):
    T, Vm = RES[res]
    _, M = theory_map(item, lib.w, T, Vm, r_cf=0.15, total=total)
    return extract(item["nu"], M, lib.w, emax=emax, mode="nearest", **kw)


def tab(f):
    r = lambda a: [None if not np.isfinite(x) else round(float(x), 3) for x in a]
    return dict(width=r(f["width"]), start=r(f["start"]), end=r(f["end"]), branch=r(f["branch"]), reset=r(f["reset"]),
                reset_jump=r(f["reset_jump"]), coverage=r(f["coverage"]))


def robust(fn):
    """Feature ranges over tolerance 3/4/5 meV and smoothing 1/1.5/2 meV (9 variants)."""
    F = [fn(**v) for v in VARIANTS]
    out = {}
    for k in ("width", "reset", "branch"):
        A = np.array([f[k] for f in F], float)
        with np.errstate(all="ignore"):
            out[k] = dict(min=[None if not np.isfinite(x) else round(float(x), 3) for x in np.nanmin(A, 0)],
                          max=[None if not np.isfinite(x) else round(float(x), 3) for x in np.nanmax(A, 0)],
                          n_found=np.isfinite(A).sum(0).tolist())
    return out


def map_misfit(a, b, emax=60.0, deg=1):
    """Mean over common fillings of 1 - max(0, rho)^2 between two theory items (the engine's misfit)."""
    sel = np.abs(lib.w) <= emax
    Q = poly_basis(lib.w[sel], deg)
    common = sorted(set(np.round(a["nu"], 3)) & set(np.round(b["nu"], 3)))
    out = []
    for n in common:
        x = (a["Af"] + 0.15 * a["Ac"])[int(np.argmin(np.abs(a["nu"] - n)))][sel]
        y = (b["Af"] + 0.15 * b["Ac"])[int(np.argmin(np.abs(b["nu"] - n)))][sel]
        x = x - Q @ (Q.T @ x); y = y - Q @ (Q.T @ y)
        rho = x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30)
        out.append(1 - max(rho, 0.0) ** 2)
    return float(np.mean(out)), len(common)


t0 = time.perf_counter()
run60, run55, qmc = run_item(OFF / "ipt_105_60_08.npz"), run_item(OFF / "ipt_105_55_08_operator.npz"), qmc_item()
n = lambda t, e: by[(t, float(e), 0.8)]
interp60 = interp_items([n(1.04, 6), n(1.06, 6)], [0.5, 0.5])
interp55 = interp_items([n(1.04, 5), n(1.04, 6), n(1.06, 5), n(1.06, 6)], [0.25] * 4)
res = dict(definitions=dict(pinned="|ridge| <= tol within |E| <= emax (default tol 4 meV, emax 60 meV, smoothing 1.5 meV)",
                            width="summed pinned filling per interval (n, n+1), n = -4..3 [nu]",
                            reset="filling of the largest ridge jump >= 8 meV within n +- 0.5, n = -4..4 [nu]",
                            branch="median energy of the strongest side maximum (|E| > 6 meV) at n+0.35..n+0.65 [meV]",
                            grid="common filling grid, step 0.1"), theory={}, experiment={})

# ---- theory: solver bias (IPT run at the QMC point vs CT-QMC, both as total A), neighbours, interpolation
theory = {"qmc (CT-QMC, total A)": (qmc, True), "ipt run 1.05/6.0/0.8 (total A)": (run60, True),
          "ipt run 1.05/6.0/0.8 (f + 0.15 c)": (run60, False), "ipt run 1.05/5.5/0.8 (f + 0.15 c)": (run55, False),
          "ipt grid 1.04/6/0.8 (total A)": (n(1.04, 6), True), "ipt grid 1.06/6/0.8 (total A)": (n(1.06, 6), True),
          "ipt INTERPOLATED 1.05/6.0/0.8 (f + 0.15 c)": (interp60, False),
          "ipt INTERPOLATED 1.05/5.5/0.8 (f + 0.15 c)": (interp55, False)}
for name, (item, total) in theory.items():
    res["theory"][name] = {r: dict(default=tab(feats(item, total, r)),
                                   robust=robust(lambda **v: feats(item, total, r, **v))) for r in RES}
bias_tab = {}
for r in RES:
    q, i = feats(qmc, True, r), feats(run60, True, r)
    pos = slice(4, 8)                                           # intervals (0,1)..(3,4); IPT is mirrored
    qw = 0.5 * (q["width"][pos] + q["width"][:4][::-1]); qr = 0.5 * (q["reset"][5:9] - q["reset"][:4][::-1])
    qb = 0.5 * (q["branch"][pos] - q["branch"][:4][::-1])
    bias_tab[r] = dict(intervals=["(0,1)", "(1,2)", "(2,3)", "(3,4)"], width_ipt=i["width"][pos].tolist(), width_qmc=qw.tolist(),
                       width_diff_ipt_minus_qmc=(i["width"][pos] - qw).tolist(), integers=[1, 2, 3, 4],
                       reset_ipt=i["reset"][5:9].tolist(), reset_qmc=qr.tolist(),
                       reset_diff_ipt_minus_qmc=(i["reset"][5:9] - qr).tolist(),
                       branch_ipt=i["branch"][pos].tolist(), branch_qmc=qb.tolist(),
                       # window edges: lower edge = re-pinning after integer n, upper edge = departure ("reset")
                       repin_ipt=i["start"][pos].tolist(), repin_qmc=(0.5 * (q["start"][pos] - q["end"][:4][::-1])).tolist(),
                       depart_ipt=i["end"][pos].tolist(), depart_qmc=(0.5 * (q["end"][pos] - q["start"][:4][::-1])).tolist(),
                       low_energy_window={f"emax{int(e)}": dict(
                           width_ipt=feats(run60, True, r, emax=e)["width"][pos].tolist(),
                           width_qmc=(lambda f_: (0.5 * (f_["width"][pos] + f_["width"][:4][::-1])).tolist())(feats(qmc, True, r, emax=e)))
                           for e in (10.0, 20.0)},
                       qmc_asymmetry_width=(q["width"][pos] - q["width"][:4][::-1]).tolist())
res["solver_bias_ipt_vs_qmc_same_point"] = bias_tab
res["offgrid_vs_neighbours"] = {
    "run 1.05/6.0 vs interpolation(1.04,1.06 @ eps 6)": map_misfit(run60, interp60),
    "run 1.05/6.0 vs grid 1.04/6": map_misfit(run60, n(1.04, 6)), "run 1.05/6.0 vs grid 1.06/6": map_misfit(run60, n(1.06, 6)),
    "grid 1.04/6 vs grid 1.06/6": map_misfit(n(1.04, 6), n(1.06, 6)),
    "run 1.05/5.5 vs bilinear interpolation (4 neighbours)": map_misfit(run55, interp55),
    "run 1.05/5.5 vs grid 1.04/5": map_misfit(run55, n(1.04, 5)), "run 1.05/5.5 vs grid 1.04/6": map_misfit(run55, n(1.04, 6)),
    "run 1.05/5.5 vs grid 1.06/5": map_misfit(run55, n(1.06, 5)), "run 1.05/5.5 vs grid 1.06/6": map_misfit(run55, n(1.06, 6)),
    "run 1.05/5.5 vs run 1.05/6.0": map_misfit(run55, run60), "note": "(mean 1 - rho^2 over common fillings, n fillings)"}

# ---- experiment: model-free features with calibration and definition robustness
for ds, pn in PANELS:
    p = load_panel(ds, pn)
    M = p["didv"].T
    emax = min(60.0, float(np.abs(p["bias"]).max()))
    f = lambda dv=0.0, **kw: extract((p["gate"] - p["V_cnp"] - dv) / p["dV"], M, p["bias"], emax=emax, **kw)
    cal = {}
    for k in ("width", "reset", "branch"):
        A = np.array([f(dv)[k] for dv in (-0.5, 0.0, 0.5)], float)
        with np.errstate(all="ignore"):
            cal[k] = [None if not np.isfinite(x) else round(float(x), 3) for x in (np.nanmax(A, 0) - np.nanmin(A, 0))]
    d0 = f()
    low = {}
    for e in (10.0, 20.0):                                       # low-energy windows: is anything pinned near E_F?
        fe = extract(nominal_nu(p), M, p["bias"], emax=min(e, emax))
        low[f"emax{int(e)}"] = dict(width=tab(fe)["width"], start=tab(fe)["start"], end=tab(fe)["end"])
    res["experiment"][p["key"]] = dict(default=tab(d0), detrended=tab(f(detrend=1)), robust=robust(lambda **v: f(**v)),
                                       low_energy_window=low,
                                       calibration_pm0p5V_range=cal, emax=emax, T_K=p["T_K"], V_mod=p["V_mod"],
                                       ridge=dict(nu=d0["nu"].tolist(), E=[None if not np.isfinite(x) else round(float(x), 2) for x in d0["ridge"]]))


# ---- model-free registration of the two scans of each device (calibration-transfer test)
def register(A, B, dVg=np.arange(-5, 5.01, 0.1), scale=np.arange(0.85, 1.1501, 0.01), dE=np.arange(-2, 2.01, 0.25),
             n_boot=1000, seed=0):
    """Find the gate offset [V], lever-arm ratio and bias offset [mV] mapping scan B onto scan A (same device)."""
    emax = min(np.abs(A["bias"]).max(), np.abs(B["bias"]).max(), 60.0)
    bs = np.abs(B["bias"]) <= emax + 1e-6
    nuB = nominal_nu(B)
    cs = (np.abs(nuB) <= 3.9) & (B["gate"] >= A["gate"].min() + 6.0) & (B["gate"] <= A["gate"].max() - 6.0)
    bias, gate, XB = B["bias"][bs], B["gate"][cs], B["didv"][np.ix_(bs, cs)]
    Q = poly_basis(bias, 1)
    prep = lambda X: (lambda Xp: Xp / (np.linalg.norm(Xp, axis=0, keepdims=True) + 1e-30))(X - Q @ (Q.T @ X))
    XBh = prep(XB)
    g0 = gate.mean()
    mis = np.empty((len(dE), len(dVg), len(scale), len(gate)))
    for i, de in enumerate(dE):
        Ab = np.array([np.interp(bias + de, A["bias"], col) for col in A["didv"].T]).T           # (n_bias_B, n_gate_A)
        for j, dv in enumerate(dVg):
            for k, sc in enumerate(scale):
                gA = g0 + (gate - g0) * sc + dv
                pos = np.clip((gA - A["gate"][0]) / (A["gate"][1] - A["gate"][0]), 0, len(A["gate"]) - 1.001)
                i0 = np.floor(pos).astype(int); fr = pos - i0
                Y = prep(Ab[:, i0] * (1 - fr) + Ab[:, i0 + 1] * fr)
                mis[i, j, k] = 1 - np.clip((XBh * Y).sum(0), 0, None) ** 2
    tot = mis.mean(-1)
    b = np.unravel_index(np.argmin(tot), tot.shape)
    lab = np.floor((nuB[cs] - nuB[cs].min()) / 0.25 + 1e-9).astype(int)
    lab = np.unique(lab, return_inverse=True)[1]
    Sb = np.stack([mis[..., lab == u].sum(-1) for u in range(lab.max() + 1)], -1).reshape(-1, lab.max() + 1)
    rng = np.random.default_rng(seed)
    cnt = np.zeros((n_boot, Sb.shape[1])); dr = rng.integers(0, Sb.shape[1], size=(n_boot, Sb.shape[1]))
    np.add.at(cnt, (np.arange(n_boot)[:, None], dr), 1.0)
    win = np.array(np.unravel_index((cnt @ Sb.T).argmin(1), tot.shape)).T
    ci = lambda v, c: [float(np.quantile(v[win[:, c]], 0.025)), float(np.quantile(v[win[:, c]], 0.975))]
    ident = (int(np.argmin(np.abs(dE))), int(np.argmin(np.abs(dVg))), int(np.argmin(np.abs(scale - 1))))
    return dict(n_col=int(cs.sum()), emax=float(emax), gate_offset_V=float(dVg[b[1]]), gate_offset_V_ci95=ci(dVg, 1),
                gate_offset_nu=float(dVg[b[1]] / A["dV"]), lever_ratio=float(scale[b[2]]), lever_ratio_ci95=ci(scale, 2),
                bias_offset_mV=float(dE[b[0]]), bias_offset_mV_ci95=ci(dE, 0), misfit_best=float(tot[b]),
                misfit_identity=float(tot[ident]), on_bound=bool(b[1] in (0, len(dVg) - 1) or b[2] in (0, len(scale) - 1)))


res["registration"] = {}
for ds, (pa, pb) in PAIRS.items():
    res["registration"][ds] = dict(reference=pa, moved=pb, **register(load_panel(ds, pa), load_panel(ds, pb)))
res["seconds"] = round(time.perf_counter() - t0, 1)
(OUT / "features.json").write_text(json.dumps(res, indent=1))
sb = res["solver_bias_ipt_vs_qmc_same_point"]["native"]
print({k: sb[k] for k in ("repin_ipt", "repin_qmc", "depart_ipt", "depart_qmc", "low_energy_window")})
print(json.dumps(res["registration"]))
for k, v in res["experiment"].items():
    print(k, json.dumps(v["low_energy_window"]))
print("seconds", res["seconds"])
