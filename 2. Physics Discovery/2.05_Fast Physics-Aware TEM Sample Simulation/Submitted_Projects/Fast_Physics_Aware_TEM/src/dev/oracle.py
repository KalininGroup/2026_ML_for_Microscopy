"""Development only: second track through the twin with the true position taken from the log: score and correlation, input and target."""
import json, os, sys, time, numpy as np
from pathlib import Path
from mlm3 import hrtem as h
import hkframe as H, hkgen as G
G.TEXTURE = "procedural"; fs = sorted(Path(sys.argv[1]).glob("*.npz")); i, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
K = ("Cs_nm", "A1_nm", "phiA1", "A2_nm", "phiA2", "tau_mrad", "illum_rad", "delta_nm")
for f in fs[i::n]:
    z = np.load(f); m, L = json.loads(str(z["meta"])), json.loads(str(z["log"])); T, I = z["target"], z["input"]; o = L[1]["optics"]; col = {k: o[k] for k in K}; t0 = time.time()
    if T.std() < 1e-3 * 3 or (T.std() / T.mean() < 0.01): pass
    gen = lambda l, px: H.generate_frame(H.description(m["sample"], *l["c"], o["df_nm"], 1024, px), col, 0)
    a = gen(L[1], L[1]["field"] / 1024); t1 = time.time(); b = gen(L[0], L[0]["field"] / 1024); c = lambda p, q: float(np.corrcoef(p.ravel(), q.ravel())[0, 1])
    k = max(range(4), key=lambda k: c(np.rot90(a, k), T)); P = np.rot90(a, k); pr = dict(input_meta=m, input=I, target=T); s = h.score_case(P, pr); s0 = h.score_case(T, pr); bt = h.baseline(I, m)
    print("%-28s turns %d corr target %.4f (baseline %.3f) corr input %.4f | k %.2f > %.2f  improvement %+.3f (target itself %.2f) | noise input %.3f target %.3f mean %.3f/%.3f  %.0f s" % (f.stem, k, c(P, T), c(bt, T), c(np.rot90(b, k), I), s["k_input"], s["k_solution"], s["improvement"], s0["improvement"],
          np.std(np.rot90(b, k) / b.mean() - I / I.mean()), np.std(P / P.mean() - T / T.mean()), P.mean(), T.mean(), t1 - t0), flush=True)
