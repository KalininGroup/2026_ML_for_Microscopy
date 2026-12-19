"""Place the real scans on the mismatch ladder: the same fit-only diagnostics as scripts/mismatch_ladder.py.

Post-seal and descriptive: nothing here changes a prediction. Folds, estimator and diagnostics are identical to the
ladder (alternating 0.5-wide filling blocks with a 0.1 buffer; cascade and nuisances selected on training columns).

    python scripts/ladder_real.py --fov 0        # -> results/ladder/real_fov0.json
"""
import os
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chreal.panels import PANELS, load_panel
from chreal.library import Library
from chreal.engine import fit_maps_multi, decode
from chreal.realfit import CONFIG, select, make_search, blocks, estimate

ap = argparse.ArgumentParser()
ap.add_argument("--fov", type=int, default=0); ap.add_argument("--out", default="results/ladder")
ap.add_argument("--n-boot", type=int, default=300); ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()
p = load_panel(*PANELS[a.fov])
bias, gate, X, nu_nom = select(p)
S = make_search(p, bias, gate)
lib = Library()
labels = lib.labels()
x = (nu_nom + CONFIG["nu_max"]) / 0.5
buf = np.minimum(x - np.floor(x), np.ceil(x) - x) * 0.5 < 0.1
fold = np.where(buf, -1, np.floor(x).astype(int) % 2)
W = np.stack([np.ones(len(nu_nom)), (fold == 0).astype(float), (fold == 1).astype(float)])
R = fit_maps_multi(lib, S, X[None], W, devices=None if a.cpu else tuple(map(int, os.environ.get('DEVICES','0,1,2,3').split(','))), topk=8)
e = estimate(R["tk_col"][:, 0, 0], labels, blocks(nu_nom, CONFIG["block_nu"]), a.n_boot, 7)
kbest = int(np.argmin(R["tk_tot"][:, 0, 0, 0]))
nz = decode(S, R["tk_cfg"][kbest, 0, 0, 0])
bounds = dict(dE0=(S.shifts[:, 0].min(), S.shifts[:, 0].max()), gamma_tip=(S.shifts[:, 1].min(), S.shifts[:, 1].max()),
              V_cnp=(S.maps[:, 0].min(), S.maps[:, 0].max()), dV_per_nu=(S.maps[:, 1].min(), S.maps[:, 1].max()))
on_bound = int(sum(abs(nz[k] - lo) < 1e-9 or abs(nz[k] - hi) < 1e-9 for k, (lo, hi) in bounds.items())
               + (nz["sigma_E"] >= max(CONFIG["sigma_E"]) - 1e-9))
held, train, th = [], [], []
for f in (1, 2):
    c = int(np.argmin(R["tk_tot"][:, f, 0, 0]))
    held.append(float(R["tk_col"][c, f, 0, 0][W[3 - f] > 0].mean())); train.append(float(R["tk_tot"][c, f, 0, 0]))
    th.append(labels[c].tolist())
rec = dict(kind="real", family=p["key"], est=e["mean"], sd_boot=e["sd_boot"], best=e["best"], misfit=e["best_misfit"],
           heldout=float(np.mean(held)), gap=float(np.mean(held) - np.mean(train)), fold_best=th, on_bound=on_bound,
           nuisance=nz)
Path(a.out).mkdir(parents=True, exist_ok=True)
(Path(a.out) / f"real_fov{a.fov}.json").write_text(json.dumps(dict(
    panel=p["key"], utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), records=[rec]), indent=1))
print(json.dumps(rec))
