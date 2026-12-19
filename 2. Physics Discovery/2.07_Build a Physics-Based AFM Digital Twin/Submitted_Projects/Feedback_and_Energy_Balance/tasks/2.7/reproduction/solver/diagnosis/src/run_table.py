"""Build per-case table: observation features + outcomes of every menu action (SIMULATED). usage: run_table.py split seed0 n_per_cause out.json"""
import sys, os, json, time, pickle
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, cases, diag, afm
split, seed0, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
MENU = {
 "none": {}, "gain_x0.25": {"gain_mult": 0.25}, "gain_x0.5": {"gain_mult": 0.5}, "gain_x3": {"gain_mult": 3.0}, "gain_x10": {"gain_mult": 10.0}, "gain_x30": {"gain_mult": 30.0},
 "speed_x0.5": {"speed_mult": 0.5}, "speed_x0.25": {"speed_mult": 0.25}, "wait": {"wait": 1800.0}, "new_tip": {"new_tip": True},
}
KI_ABS = [800, 1500, 2500, 4000]
rows = []; t0 = time.time()
for ci, cause in enumerate(cases.CAUSES):
    for i in range(n):
        seed = seed0 + i       # the same seed index across causes -> same nuisance draw (paired design)
        c = cases.draw_case(seed, split, cause); h, info = cases.build(c)
        base = cases.run(c, h); mb = cases.metrics(c, h, base)
        f = diag.features(diag.observe(base, c))
        # reference scan = known-good settings on the same sample (defines the force ceiling)
        cref = dict(c); cref.update(cause="none", rho=c["rho_ok"], vmul=1.0, drift=c["drift_bg"], tau_th=0.0, R_mult=1.0)
        ref = cases.run(cref, h); mref = cases.metrics(cref, h, ref)
        outc = {"none": mb}
        for name, act in MENU.items():
            if name == "none": continue
            outc[name] = cases.metrics(c, h, cases.run(c, h, act))
        for ki in KI_ABS:
            outc["Ki_%d" % ki] = cases.metrics(c, h, cases.run(c, h, {"Ki_abs": float(ki)}))
        rows.append(dict(seed=seed, cause=cause, family=c["family"], features=f, outcomes=outc, ref=mref, info={k: float(v) for k, v in info.items()},
                         meta=dict(rho=c["rho"], vmul=c["vmul"], v=base["v"], Ki=base["Ki"], F0=c["F0"], k=c["k"], E=c["E"], R=base["R"])))
        # keep the observables to allow re-computation of features
        np.savez_compressed(out.replace(".json", "_obs_%s_%d.npz" % (cause, seed)), z_tr=base["z_tr"], z_rt=base["z_rt"], e_tr=base["e_tr"], e_rt=base["e_rt"])
    print(cause, "done", round(time.time()-t0), "s", flush=True)
json.dump(rows, open(out, "w"))
