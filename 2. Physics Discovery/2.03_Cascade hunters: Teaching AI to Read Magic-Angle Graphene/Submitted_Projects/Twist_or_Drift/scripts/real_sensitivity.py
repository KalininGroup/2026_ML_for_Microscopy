"""Blind sensitivity analysis of the real fits: how much do theta, eps, w0/w1 move when the analyst's choices move?

Secondary analysis (pre-registered as such); the sealed table always uses realfit.CONFIG. Each alternative changes
one choice: nuisance bounds (wide / tight), background order, energy window, filling window, bootstrap block.

    python scripts/real_sensitivity.py          # four GPUs, about two minutes -> results/real/sensitivity.json
"""
import json, sys, time
import os
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chreal.panels import PANELS, load_panel
from chreal.library import Library
from chreal.realfit import CONFIG, fit_panel

ALT = {
    "registered": {},
    "wide nuisance bounds": dict(dE0=(-6.0, 6.0, 0.5), gamma=(-2.0, 2.0, 0.25), dVcnp=(-4.0, 4.0, 0.25),
                                 dV_rel=(-0.16, 0.16, 0.01), sigma_E=(0.0, 1.0, 2.0, 4.0, 8.0)),
    "tight nuisance bounds": dict(dE0=(-1.0, 1.0, 0.5), gamma=(-0.5, 0.5, 0.25), dVcnp=(-0.5, 0.5, 0.25),
                                  dV_rel=(-0.02, 0.02, 0.01)),
    "background order 0": dict(poly_deg=0), "background order 2": dict(poly_deg=2),
    "energy window 40 meV": dict(emax=40.0), "filling window 3.0": dict(nu_max=3.0),
    "bootstrap block 0.5": dict(block_nu=0.5),
}
dev = None if "--cpu" in sys.argv else tuple(map(int, os.getenv('DEVICES','0,1,2,3').split(',')))
lib = Library()
names = lib.names
out, t0 = {}, time.perf_counter()
for label, change in ALT.items():
    cfg = dict(CONFIG, **change)
    out[label] = {}
    for ds, pn in PANELS:
        p = load_panel(ds, pn)
        t = time.perf_counter()
        r = fit_panel(lib, p, cfg=cfg, devices=dev)
        out[label][p["key"]] = dict(mean=r["mean"], sd_boot=r["sd_boot"], best=r["best"], best_name=names[r["best_index"]],
                                    best_misfit=r["best_misfit"], nuisance=r["nuisance"], n_col=r["n_col"],
                                    search=r["search"], seconds=round(time.perf_counter() - t, 2))
    print(label, {k.split("/")[1]: [round(x, 3) for x in v["mean"]] + [round(v["best_misfit"], 3)] for k, v in out[label].items()},
          round(time.perf_counter() - t0, 1), "s", flush=True)
keys = list(out["registered"])
spread = {k: dict(theta=[min(out[a][k]["mean"][0] for a in ALT), max(out[a][k]["mean"][0] for a in ALT)],
                  eps=[min(out[a][k]["mean"][1] for a in ALT), max(out[a][k]["mean"][1] for a in ALT)],
                  w0w1=[min(out[a][k]["mean"][2] for a in ALT), max(out[a][k]["mean"][2] for a in ALT)]) for k in keys}
Path("results/real/sensitivity.json").write_text(json.dumps(dict(alternatives=out, spread=spread,
                                                                    created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))
print("spread", json.dumps(spread))
print("wide-bounds nuisances", {k.split("/")[1]: {a: round(b, 2) for a, b in out["wide nuisance bounds"][k]["nuisance"].items()} for k in keys})
