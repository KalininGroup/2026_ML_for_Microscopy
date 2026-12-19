"""Synthetic controls in the field of view of each real panel (public forward model, fresh seeds, GPUs).

For every panel geometry (bias grid, gate grid, published calibration, temperature, lock-in):
  in-library   each of the 86 IPT cascades rendered once with random instrument nuisances and medium noise,
               fitted with the full library                               -> identifiability in that field of view
  LOCO         the same maps fitted with the true cascade removed          -> off-library error floor (sigma term b)
  off-grid     real tbg-ipt runs at (1.05, 5.5, 0.8) and (1.05, 6.0, 0.8)  -> truth between grid nodes
  solver bias  CT-QMC total A versus the matched IPT run rendered as total A (same projection, same point)
               fitted with the IPT library                                 -> shift caused by the solver alone

    python scripts/real_synth.py --panel 0 --out results/real/synth     (panel index 0..3; ~1 min each on 4 GPUs)
    add --cpu for the NumPy fallback (slow), --n-grid 12 for a quick subset
"""
import argparse, json, sys, time
import os
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from chreal.panels import PANELS, load_panel
from chreal.library import Library, add_qmc, add_run
from chreal.engine import fit_maps
from chreal.realfit import CONFIG, select, make_search, blocks, estimate

ap = argparse.ArgumentParser()
ap.add_argument("--panel", type=int, required=True); ap.add_argument("--out", default="results/real/synth")
ap.add_argument("--seed", type=int, default=20261218); ap.add_argument("--n-ref", type=int, default=8)
ap.add_argument("--n-grid", type=int, default=0, help="use only the first N grid cascades as truths (0 = all)")
ap.add_argument("--n-boot", type=int, default=500); ap.add_argument("--cpu", action="store_true")
ap.add_argument("--offgrid", default="results/real/offgrid")
ap.add_argument("--legacy-qmc-order", action="store_true",
                help="read the CT-QMC file in file order, as when the sealed table was made (see chreal.library.load_qmc)")
a = ap.parse_args()
t0 = time.perf_counter()
dataset, panel = PANELS[a.panel]
p = load_panel(dataset, panel)
bias, gate, _, nu_nom = select(p)
S = make_search(p, bias, gate)
lib = Library()
n_grid = len(lib)
labels = lib.labels()
ref = Library(names=[])                                       # reference truths only (never candidates)
k_q = add_qmc(ref, legacy_order=a.legacy_qmc_order)
k_60 = add_run(ref, f"{a.offgrid}/ipt_105_60_08.npz", "ipt_offgrid_1.05_6.0_0.8", 1.05, 6.0, 0.8)
k_55 = add_run(ref, f"{a.offgrid}/ipt_105_55_08_operator.npz", "ipt_offgrid_1.05_5.5_0.8", 1.05, 5.5, 0.8)


def draw(rng, r_cf=None):
    q = nuisance_off()
    sgn = lambda: rng.choice([-1.0, 1.0])
    q.update(V_cnp=p["V_cnp"] + rng.uniform(-1, 1), dV_per_nu=p["dV"] * (1 + rng.uniform(-0.04, 0.04)),
             dE0=rng.uniform(-1.5, 1.5), gamma_tip=rng.uniform(-0.5, 0.5), T_exp=p["T_K"], V_mod=p["V_mod"],
             sigma_E=rng.uniform(0, 2), sigma_nu=rng.uniform(0, 0.03),
             r_cf=rng.uniform(0, 0.3) if r_cf is None else r_cf,
             kappa=sgn() * 0.15 * rng.uniform(0.7, 1.3), c1=sgn() * 1e-3 * rng.uniform(0.7, 1.3),
             c2=sgn() * 5e-6 * rng.uniform(0.7, 1.3), noise_white=0.035, noise_floor=0.012, noise_pink=0.01,
             col_jitter=0.05, p_glitch=0.02, current_noise=0.005)
    return q


truths = [("grid", lib, k, None) for k in range(n_grid if a.n_grid == 0 else a.n_grid)]
for _ in range(a.n_ref):
    truths += [("offgrid-1.05-6.0", ref, k_60, None), ("offgrid-1.05-5.5", ref, k_55, None),
               ("ipt-matched-total", ref, k_60, 1.0), ("qmc-total", ref, k_q, 1.0)]
ss = np.random.SeedSequence([a.seed, a.panel]).spawn(len(truths))
maps, recs = [], []
for (kind, L, k, r_cf), s in zip(truths, ss):
    rng = np.random.default_rng(s)
    q = draw(rng, r_cf)
    with np.errstate(over="ignore"):
        pe = make_pseudo(L.cascade(k), q, Grid(bias, gate), rng, max_nu_gap=0.151, clip_gate=False)
    maps.append(pe["didv"])
    it = L.items[k]
    recs.append(dict(kind=kind, name=it["name"], truth=[it["theta"], it["eps"], it["w0w1"]], index=k if L is lib else None,
                     nuis={kk: float(q[kk]) for kk in ("V_cnp", "dV_per_nu", "dE0", "gamma_tip", "sigma_E", "r_cf")}))
XB = np.stack(maps)
t_gen = time.perf_counter() - t0
lab = blocks(nu_nom, CONFIG["block_nu"])
res, t_fit = [], 0.0
for lo in range(0, len(XB), 32):                              # batches of 32 maps
    r = fit_maps(lib, S, XB[lo:lo + 32], devices=None if a.cpu else tuple(map(int, os.getenv('DEVICES','0,1,2,3').split(','))), topk=8)
    t_fit += r["timing"]["wall_s"]
    for b in range(r["tk_col"].shape[1]):
        rec = recs[lo + b]
        tk = r["tk_col"][:, b]
        rec["full"] = estimate(tk, labels, lab, a.n_boot, a.seed)
        if rec["kind"] == "grid":
            rec["loco"] = estimate(tk, labels, lab, a.n_boot, a.seed, exclude=rec["index"])
        res.append(rec)


def err(recs_, key, est):
    d = np.array([np.array(r[key][est]) - np.array(r["truth"]) for r in recs_])
    return dict(n=len(d), rms=np.sqrt((d ** 2).mean(0)).tolist(), mae=np.abs(d).mean(0).tolist(), bias=d.mean(0).tolist())


G = [r for r in res if r["kind"] == "grid"]
exact = np.mean([np.allclose(r["full"]["best"], r["truth"]) for r in G])
near = np.mean([abs(r["full"]["best"][0] - r["truth"][0]) <= 0.021 and abs(r["full"]["best"][1] - r["truth"][1]) <= 1.0001
                and abs(r["full"]["best"][2] - r["truth"][2]) < 1e-6 for r in G])
summary = dict(panel=p["key"], n_col=len(gate), n_bias=len(bias), search=S.describe(), seed=a.seed, n_boot=a.n_boot,
               in_library=dict(exact_best=float(exact), near_best=float(near), mean_est=err(G, "full", "mean"),
                               best_est=err(G, "full", "best")),
               loco=dict(mean_est=err(G, "loco", "mean"), best_est=err(G, "loco", "best")), references={},
               timing=dict(generate_s=round(t_gen, 1), fit_s=round(t_fit, 1), maps=len(XB),
                           backend="numpy-float64" if a.cpu else 'cupy-float32 x%d'%len(os.getenv('DEVICES','0,1,2,3').split(','))))
for kind in ("offgrid-1.05-6.0", "offgrid-1.05-5.5", "ipt-matched-total", "qmc-total"):
    R = [r for r in res if r["kind"] == kind]
    m = np.array([r["full"]["mean"] for r in R]); bst = np.array([r["full"]["best"] for r in R])
    summary["references"][kind] = dict(truth=R[0]["truth"], n=len(R), mean_est=m.mean(0).tolist(), sd_est=m.std(0).tolist(),
                                       best_est_mean=bst.mean(0).tolist(), misfit=float(np.mean([r["full"]["best_misfit"] for r in R])),
                                       err=err(R, "full", "mean"))
q_, i_ = summary["references"]["qmc-total"], summary["references"]["ipt-matched-total"]
summary["solver_shift_qmc_minus_matched_ipt"] = (np.array(q_["mean_est"]) - np.array(i_["mean_est"])).tolist()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
tag = p["key"].replace("/", "_")
(out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1))
(out / f"{tag}_records.json").write_text(json.dumps(res))
print(json.dumps({k: summary[k] for k in ("panel", "in_library", "loco", "solver_shift_qmc_minus_matched_ipt", "timing")}, indent=None))
print(json.dumps(summary["references"]))
