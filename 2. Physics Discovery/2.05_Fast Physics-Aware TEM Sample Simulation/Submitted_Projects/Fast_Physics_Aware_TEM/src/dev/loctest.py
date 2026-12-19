"""Development only: position found from the input image against the log."""
import json, os, sys, time, traceback, numpy as np
from pathlib import Path
import hkframe as H, hkgen as G, hkregister as R
G.TEXTURE = "procedural"; fs = [f for f in sorted(Path(sys.argv[1]).glob("*.npz")) if not os.environ.get("SEL") or any(a in f.stem for a in os.environ["SEL"].split(","))]; i, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
K = ("Cs_nm", "A1_nm", "phiA1", "A2_nm", "phiA2", "tau_mrad", "illum_rad", "delta_nm")
for f in fs[i::n]:
    z = np.load(f); m, L = json.loads(str(z["meta"])), json.loads(str(z["log"])); col = {k: L[0]["optics"][k] for k in K}; t = time.time()
    try:
        d = H.description(m["sample"], m["x_nm"], m["y_nm"], m["defocus_nm"]); r = R.locate(np.rot90(z["input"], 1).copy(), m["px_nm"], d, col, log=lambda *a: print("   ", f.stem, *a, flush=True)); c = L[0]["c"]
        print("RESULT %-26s" % f.stem, "true offset (%.1f, %.1f)" % (c[0] - m["x_nm"], c[1] - m["y_nm"]), "EMPTY" if r is None else "error (%.3f, %.3f) nm  corr %.3f peak %.0f" % (r[0] - c[0], r[1] - c[1], r[2]["corr"], r[2]["peak"]), " %.0f s" % (time.time() - t), flush=True)
    except Exception: print("RESULT %-26s" % f.stem, "ERROR", traceback.format_exc().replace("\n", " | ")[-400:], flush=True)
