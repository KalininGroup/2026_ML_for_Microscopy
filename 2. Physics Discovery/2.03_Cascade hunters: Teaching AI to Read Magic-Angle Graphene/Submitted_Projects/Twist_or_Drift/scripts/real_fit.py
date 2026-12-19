"""Blind fit of the four real panels (spectra + calibration only) and the sealed table real_predictions.csv.

Runs the pre-registered estimator (results/real/PREREG_REAL.md) on each panel, the controls and the feature
ablations, combines the bootstrap spread with the synthetic off-library floor and the solver shift (from
scripts/real_synth.py), and writes results/real/blind_fit.json plus real_predictions.csv. It never reads a measured
angle: the comparison happens in scripts/real_compare_measured.py after the table has been sealed.

    python scripts/real_fit.py                 # four GPUs (float32); add --cpu for the NumPy float64 fallback
"""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chreal.panels import PANELS, PAIRS, load_panel, nominal_nu
from chreal.library import Library
from chreal.realfit import CONFIG, fit_panel

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/real"); ap.add_argument("--csv", default="real_predictions.csv")
ap.add_argument("--synth", default="results/real/synth"); ap.add_argument("--cpu", action="store_true")
ap.add_argument("--panels", default="0,1,2,3"); ap.add_argument("--no-baseline", action="store_true")
ap.add_argument("--primary-float64", action="store_true",
                help="numerical check only: primary fits in float64 on the GPUs (the sealed table used the default float32)")
a = ap.parse_args()
dev = None if a.cpu else (0, 1, 2, 3)
lib = Library()
labels = lib.labels()
names = lib.names
t0 = time.perf_counter()


def slim(r):
    """JSON-friendly part of a fit result."""
    top = np.argsort(r["total"])[:5]
    f = np.argsort(-r["freq"])[:5]
    return dict(mean=r["mean"], sd_boot=r["sd_boot"], best=r["best"], best_name=names[r["best_index"]],
                best_misfit=r["best_misfit"], mode_freq=r["mode_freq"], nuisance=r["nuisance"], n_col=r["n_col"],
                n_bias=r["n_bias"], nu_range=r["nu_range"], bias_range=r["bias_range"],
                top5=[dict(name=names[k], misfit=float(r["total"][k])) for k in top],
                top5_freq=[dict(name=names[k], freq=float(r["freq"][k])) for k in f if r["freq"][k] > 0],
                total=[float(x) for x in r["total"]], freq=[float(x) for x in r["freq"]])


def baseline_control(p):
    """Official Baseline matcher with the published gate calibration (no nuisance search)."""
    from cascade_hunters.baseline import Baseline, DV
    nu = nominal_nu(p)
    sel = np.abs(nu) <= 4.0
    with np.errstate(over="ignore"):
        b = Baseline(bias=p["bias"])
    r = b.predict(p["didv"][:, sel], nu[sel] * DV)
    return dict(theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], cascade=r["cascade"], correlation=r["score"])


ABLATIONS = {                                   # which part of the map drives the fit
    "low-energy |V|<=8 (pinning, resets)": dict(e_hi=8.0),
    "side branches 8<|V|<=60": dict(e_lo=8.0),
    "near-integer fillings (resets)": dict(nu_filter="near-integer"),
    "mid-fillings (pinned windows)": dict(nu_filter="mid-filling"),
    "hole side": dict(nu_filter="hole"), "electron side": dict(nu_filter="electron"),
}
res = {}
for i in [int(x) for x in a.panels.split(",")]:
    ds, pn = PANELS[i]
    p = load_panel(ds, pn)
    r = fit_panel(lib, p, devices=dev, dtype=np.float64 if a.primary_float64 else None)
    entry = dict(primary=slim(r), timing_s=r["timing"]["wall_s"], search=r["search"],
                 calibration=dict(published_V_cnp=p["V_cnp"], published_dV=p["dV"], T_K=p["T_K"], V_mod=p["V_mod"]))
    np.savez_compressed(Path(a.out) / f"fit_{ds}_{pn}.npz", total=r["total"], freq=r["freq"], nu_cols=r["nu_cols"],
                        col_best=r["col_best"], labels=labels, cfg_all=r["cfg_all"])
    entry["fixed_calibration"] = slim(fit_panel(lib, p, devices=dev, fixed_calibration=True))
    entry["ablations"] = {}
    for name, sel in ABLATIONS.items():
        try:
            entry["ablations"][name] = slim(fit_panel(lib, p, devices=dev, **sel))
        except Exception as e:                                   # e.g. no column on the electron side of a scan
            entry["ablations"][name] = dict(skipped=f"{type(e).__name__}: {e}"[:160])
    if not a.no_baseline:
        entry["baseline_nominal"] = baseline_control(p)
    res[p["key"]] = entry
    print(p["key"], "fitted in", round(time.perf_counter() - t0, 1), "s", flush=True)

# common field of view within each device (scan-consistency control)
common = {}
for ds, (pa, pb) in PAIRS.items():
    A, B = load_panel(ds, pa), load_panel(ds, pb)
    nuA, nuB = nominal_nu(A), nominal_nu(B)
    lo, hi = max(nuA.min(), nuB.min()), min(nuA.max(), nuB.max())
    e = float(min(np.abs(A["bias"]).max(), np.abs(B["bias"]).max(), CONFIG["emax"]))
    common[ds] = {pn: slim(fit_panel(lib, P, devices=dev, nu_lo=lo, nu_hi=hi, e_hi=e)) for pn, P in ((pa, A), (pb, B))}
    common[ds]["window"] = dict(nu=[float(lo), float(hi)], emax=e)

# sigma = bootstrap (+) LOCO floor (+) solver shift (eps), all from files written by real_synth.py
rows = []
for key, entry in res.items():
    s = json.loads((Path(a.synth) / f"{key.replace('/', '_')}_summary.json").read_text())
    loco = np.array(s["loco"]["mean_est"]["rms"]); shift = np.array(s["solver_shift_qmc_minus_matched_ipt"])
    boot = np.array(entry["primary"]["sd_boot"]); mean = np.array(entry["primary"]["mean"])
    sig = np.sqrt(boot ** 2 + loco ** 2 + np.array([0.0, shift[1] ** 2, 0.0]))
    entry["sigma"] = dict(bootstrap=boot.tolist(), loco_floor=loco.tolist(), solver_shift=shift.tolist(), total=sig.tolist())
    entry["theta_on_grid_edge"] = bool(mean[0] <= 1.005 or mean[0] >= 1.095)
    ds, pn = key.split("/")
    rows.append([ds, pn] + [f"{v:.4f}" for v in mean] + [f"{v:.4f}" for v in sig])

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / "blind_fit.json").write_text(json.dumps(dict(
    config={k: (list(v) if isinstance(v, tuple) else v) for k, v in CONFIG.items()},
    backend="numpy-float64" if a.cpu else "cupy x4 (primary fits float64; controls and ablations float32)",
    library=names, panels=res, common_field_of_view=common, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))
if len(rows) == len(PANELS):
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "panel", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"])
        w.writerows(rows)
    h = hashlib.sha256(Path(a.csv).read_bytes()).hexdigest()
    (out / "blind_table_hash.json").write_text(json.dumps(dict(
        file=a.csv, sha256=h, written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        blind_fit_sha256=hashlib.sha256((out / "blind_fit.json").read_bytes()).hexdigest()), indent=1))
    print("wrote", a.csv, "sha256", h)
for r_ in rows:
    print(",".join(r_))
print("total", round(time.perf_counter() - t0, 1), "s")
