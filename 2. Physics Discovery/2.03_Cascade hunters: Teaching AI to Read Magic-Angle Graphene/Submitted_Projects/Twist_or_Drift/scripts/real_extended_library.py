"""Post-seal diagnostic: would the estimates have moved if the library had reached beyond 1.00-1.10 degrees?

The Oh device (1.13 deg) lies outside the 86-cascade library, so an error of at least 0.03 deg was unavoidable. Codex
solved four extra cascades with the same solver settings at eps = 6, w0/w1 = 0.8 and theta = 0.96, 0.98, 1.12, 1.14
(parameters from the published THF tables; convergence checks next to the files). Here each real scan is refitted
with the registered estimator on the 86 library members plus these four. Prediction written before running: if the
library edge were the reason for the Oh errors, the Oh scans should select 1.12 or 1.14 and the Wong scans
(1.06 deg) should not move. The four extra members exist for one (eps, w0/w1) pair only, so a null result is weaker
than a positive one. Nothing here changes a prediction; the 86-member estimate is recomputed and compared with
the sealed table as a check. Control added after the first run: two in-range runs made by the same pipeline as the
extra members (1.03 and 1.07 deg) are fitted too and reported next to their library neighbours, to test whether that
pipeline differs systematically from the official library. They never enter an estimate.

    python scripts/real_extended_library.py            # -> results/real/extended_library.json
"""
import os
import argparse, csv, glob, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chreal.panels import PANELS, load_panel
from chreal.library import Library, add_run
from chreal.engine import fit_maps
from chreal.realfit import CONFIG, select, make_search, blocks, estimate

ap = argparse.ArgumentParser()
ap.add_argument("--panels", default="0,1,2,3"); ap.add_argument("--boundary", default="results/offgrid_codex/boundary")
ap.add_argument("--out", default="results/real/extended_library.json"); ap.add_argument("--cpu", action="store_true")
ap.add_argument("--controls", default="results/offgrid_codex", help="in-range runs of the same pipeline (1.03, 1.07 deg)")
a = ap.parse_args()
sealed = {(r["dataset"], r["panel"]): r for r in csv.DictReader((ROOT / "real_predictions.csv").open())}
res = dict(note="post-seal diagnostic; no prediction is changed", config_seed=CONFIG["seed"], n_boot=CONFIG["n_boot"], panels={})
for k in (int(x) for x in a.panels.split(",")):
    ds, pn = PANELS[k]
    p = load_panel(ds, pn)
    bias, gate, X, nu_nom = select(p)
    S = make_search(p, bias, gate)
    lib = Library(); n0 = len(lib); extra = []
    for f in sorted(glob.glob(str(ROOT / a.boundary / "ipt_*_60_80.npz"))):
        th = int(Path(f).stem.split("_")[1]) / 100
        add_run(lib, f, f"boundary_th{th:.2f}_eps6_w0.8", th, 6.0, 0.8); extra.append(th)
    n1 = len(lib); ctrl = []
    for th in ("103", "107"):                                # control: in-range runs made by the same pipeline as the extra members
        hits = sorted(glob.glob(str(ROOT / a.controls / f"ipt_{th}_60_80*.npz")))
        if hits:
            add_run(lib, hits[0], f"control_th{int(th) / 100:.2f}_eps6_w0.8", int(th) / 100, 6.0, 0.8); ctrl.append(int(th) / 100)
    labels = lib.labels()
    assert n1 == n0 + len(extra) and len(labels) == n1 + len(ctrl) and np.allclose(labels[n0:n1, 0], extra)
    t = time.perf_counter()
    R = fit_maps(lib, S, X[None], devices=None if a.cpu else tuple(map(int, os.environ.get('DEVICES','0,1,2,3').split(','))), topk=CONFIG["topk"])
    tk = R["tk_col"][:, 0]                                   # (cascades, top nuisance settings, gate columns)
    lab = blocks(nu_nom, CONFIG["block_nu"])
    e86 = estimate(tk[:n0], labels[:n0], lab, CONFIG["n_boot"], CONFIG["seed"])
    e90 = estimate(tk[:n1], labels[:n1], lab, CONFIG["n_boot"], CONFIG["seed"])   # controls never enter an estimate
    best = R["tk_tot"][:, 0, 0]                              # best misfit of every member
    order = np.argsort(best[:n1])                            # ranks among the 90 members
    row = sealed[(ds, pn)]
    res["panels"][f"{ds}/{pn}"] = dict(
        sealed_theta=float(row["theta"]), library86=dict(mean=e86["mean"], sd_boot=e86["sd_boot"], best=e86["best"], best_misfit=e86["best_misfit"]),
        reproduces_sealed_theta_eps_w=[f"{v:.4f}" for v in e86["mean"]] == [row["theta"], row["eps"], row["w0w1"]],
        extended90=dict(mean=e90["mean"], sd_boot=e90["sd_boot"], best=e90["best"], best_misfit=e90["best_misfit"]),
        extra_members=[dict(theta=float(labels[i, 0]), best_misfit=float(best[i]), rank_among_90=int(np.where(order == i)[0][0]) + 1)
                       for i in range(n0, n1)],
        best_misfit_by_theta_eps6_w08={f"{labels[i, 0]:.2f}": float(best[i]) for i in range(n1)
                                       if abs(labels[i, 1] - 6) < 1e-9 and abs(labels[i, 2] - 0.8) < 1e-9},
        pipeline_control=[dict(theta=float(labels[i, 0]), best_misfit=float(best[i])) for i in range(n1, len(labels))],
        seconds=round(time.perf_counter() - t, 1))
    q = res["panels"][f"{ds}/{pn}"]
    print(ds, pn, "sealed", row["theta"], "| 86:", [round(v, 4) for v in e86["mean"]], "same as sealed:", q["reproduces_sealed_theta_eps_w"],
          "| 90:", [round(v, 4) for v in e90["mean"]], "best", e90["best"], round(e90["best_misfit"], 4),
          "| extra", [(m["theta"], round(m["best_misfit"], 4), m["rank_among_90"]) for m in q["extra_members"]],
          "| control", [(m["theta"], round(m["best_misfit"], 4)) for m in q["pipeline_control"]], flush=True)
res["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
(ROOT / a.out).write_text(json.dumps(res, indent=1))
