"""Layer D of the transfer study (measured scans, no angles): does a library corrected with the transport learned on
theory fit held-out fillings of the real scans better than the original library?

Protocol: results/transfer_model/PREREG_TRANSFER.md, Sections 10 and 14 (A6, A8). Nothing is trained or tuned here and
no measured twist angle is read (chreal.panels whitelists spectra and calibration only). Code path of
scripts/ladder_real.py: alternating 0.5-wide filling blocks with 0.1 buffers; cascade and nuisances are selected on
one fold and the misfit is read on the other.

    python scripts/transfer_layerD.py --arm registered     # -> results/transfer_model/layerD_registered.json
"""
import os
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import transfer_common as tc
import transfer_library as tl
from chreal.panels import PANELS, PAIRS, load_panel
from chreal.engine import fit_maps_multi, decode
from chreal.realfit import CONFIG, select, make_search, blocks, estimate

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=list(tl.ARMS), default="registered"); ap.add_argument("--libraries", default="")
ap.add_argument("--panels", default="0,1,2,3"); ap.add_argument("--out", default=""); ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()
out = Path(a.out) if a.out else tc.OUT / f"layerD_{a.arm}.json"
parts = out.with_name(out.stem + "_parts")
stamp = json.loads((tc.OUT / "prereg_stamp.json").read_text())
assert stamp["prereg_sha256"] == tc.sha256(tc.OUT / "PREREG_TRANSFER.md"), "protocol changed after the stamp"
fits = tl.load_fits()
specs = tl.library_specs(fits)
if a.libraries:
    specs = {k: specs[k] for k in a.libraries.split(",")}
sig = dict(common=tc.sha256(HERE / "transfer_common.py"), library=tc.sha256(HERE / "transfer_library.py"), layer=tc.sha256(Path(__file__)),
           arm=a.arm, confirm=tc.sha256(tc.OUT / "confirm.json"))
panels = [int(k) for k in a.panels.split(",")]
geom = {}
for k in panels:
    p = load_panel(*PANELS[k])
    bias, gate, X, nu_nom = select(p)
    S = make_search(p, bias, gate, dict(CONFIG, r_cf=tl.ARMS[a.arm]))
    x = (nu_nom + CONFIG["nu_max"]) / 0.5                            # folds exactly as in scripts/ladder_real.py
    buf = np.minimum(x - np.floor(x), np.ceil(x) - x) * 0.5 < 0.1
    fold = np.where(buf, -1, np.floor(x).astype(int) % 2)
    W = np.stack([np.ones(len(nu_nom)), (fold == 0).astype(float), (fold == 1).astype(float)])
    geom[k] = dict(p=p, X=X, S=S, W=W, nu=nu_nom, lab=blocks(nu_nom, CONFIG["block_nu"]))

res = {}
for name, spec in specs.items():
    f = parts / f"{name.replace('@', '_at_')}.json"
    if f.exists() and json.loads(f.read_text())["sig"] == sig and set(json.loads(f.read_text())["result"]["panels"]) >= {PANELS[k][0] + "/" + PANELS[k][1] for k in panels}:
        res[name] = json.loads(f.read_text())["result"]; continue
    t0 = time.perf_counter()
    lib = tl.corrected_library(spec)
    labels = lib.labels()
    rec = {}
    for k in panels:
        g = geom[k]
        R = fit_maps_multi(lib, g["S"], g["X"][None], g["W"], devices=None if a.cpu else tuple(map(int, os.environ.get('DEVICES','0,1,2,3').split(','))), topk=8)
        e = estimate(R["tk_col"][:, 0, 0], labels, g["lab"], 300, 7)
        kb = int(np.argmin(R["tk_tot"][:, 0, 0, 0]))
        held, train, pick = [], [], []
        for fo in (1, 2):                                            # select on fold fo, read the other fold
            c = int(np.argmin(R["tk_tot"][:, fo, 0, 0]))
            held.append(float(R["tk_col"][c, fo, 0, 0][g["W"][3 - fo] > 0].mean())); train.append(float(R["tk_tot"][c, fo, 0, 0]))
            pick.append(labels[c].tolist())
        rec[g["p"]["key"]] = dict(heldout=float(np.mean(held)), heldout_by_fold=held, train_by_fold=train, fold_best=pick,
                                  full_misfit=float(R["tk_tot"][kb, 0, 0, 0]), full_best=labels[kb].tolist(), full_mean=e["mean"],
                                  nuisance=decode(g["S"], R["tk_cfg"][kb, 0, 0, 0]), n_col=int(len(g["nu"])),
                                  n_fold=[int(g["W"][1].sum()), int(g["W"][2].sum())])
    res[name] = dict(spec=None if spec is None else dict(method=spec[0], x=spec[1]), panels=rec, seconds=round(time.perf_counter() - t0, 1))
    parts.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(dict(sig=sig, result=res[name]))); tmp.replace(f)
    print(name, "done in", res[name]["seconds"], "s", flush=True)

# H5, by device: change of the held-out misfit against the original library, averaged over the two scans of a device
summary = {}
if "original" in res and len(panels) == 4:
    for name in res:
        if name == "original":
            continue
        dev = {ds: float(np.mean([res[name]["panels"][f"{ds}/{pn}"]["heldout"] - res["original"]["panels"][f"{ds}/{pn}"]["heldout"] for pn in pns]))
               for ds, pns in PAIRS.items()}
        summary[name] = dict(change_by_device={k: round(v, 5) for k, v in dev.items()}, mean_change=round(float(np.mean(list(dev.values()))), 5),
                             change_by_scan={key: round(res[name]["panels"][key]["heldout"] - res["original"]["panels"][key]["heldout"], 5) for key in res[name]["panels"]},
                             H5=bool(all(v < 0 for v in dev.values()) and np.mean(list(dev.values())) <= -0.02))
out.write_text(json.dumps(dict(protocol=stamp["prereg_sha256"], arm=a.arm, r_cf=list(tl.ARMS[a.arm]), sig=sig, fits={str(T): v for T, v in fits.items()},
                               note="no measured angle is read; fitted parameters are listed for completeness only",
                               summary=summary, libraries=res, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))
for name in res:
    print(f"{a.arm:10s} {name:10s} held-out " + " ".join(f"{key.split('/')[1]} {v['heldout']:.4f}" for key, v in res[name]["panels"].items())
          + (f" | change by device {summary[name]['change_by_device']} mean {summary[name]['mean_change']} H5 {summary[name]['H5']}" if name in summary else ""))
