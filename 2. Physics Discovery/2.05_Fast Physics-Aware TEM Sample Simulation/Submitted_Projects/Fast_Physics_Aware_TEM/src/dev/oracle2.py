"""Development only: known position, illumination from the input image."""
import json, os, sys, time, numpy as np
from pathlib import Path
from mlm3 import hrtem as h
import hkframe as H, hkgen as G, hkregister as R
G.TEXTURE = "procedural"; fs = sorted(Path(sys.argv[1]).glob("*.npz")); i, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
K = ("Cs_nm", "A1_nm", "phiA1", "A2_nm", "phiA2", "tau_mrad", "illum_rad", "delta_nm")
for f in fs[i::n]:
    z = np.load(f); m, L = json.loads(str(z["meta"])), json.loads(str(z["log"])); T, I = z["target"], np.rot90(z["input"], 1); o = L[1]["optics"]; col = {k: o[k] for k in K}
    if abs(I.std() - .0773) < .0025: print(f.stem, "vacuum"); continue
    gen = lambda l: H.generate_frame(H.description(m["sample"], *l["c"], o["df_nm"], 1024, l["field"] / 1024), col, 0)
    a, b = gen(L[1]), gen(L[0]); c = lambda p, q: float(np.corrcoef(p.ravel(), q.ravel())[0, 1]); pr = dict(input_meta=m, input=z["input"], target=T); out = []
    for od in (0, 2, 4, 6, 8):
        il = R.illumination(I, b, L[0]["field"] / 1024, od)(1024, L[1]["field"] / 1024); p = np.rot90(a * il, 3); s = h.score_case(p, pr); out.append("order %d: %.2f %+.2f corr %.4f" % (od, s["k_solution"], s["improvement"], c(p, T)))
    print("%-26s" % f.stem, " | ".join(out), "| light range %.3f-%.3f" % (il.min(), il.max()), "shift input vs sim", np.round(R.shift_between(I, b), 3), flush=True)
    np.savez_compressed(Path(sys.argv[1]).parent / "twin_dbg" / (f.stem + ".npz"), sim_t=a.astype(np.float32), sim_i=b.astype(np.float32))
