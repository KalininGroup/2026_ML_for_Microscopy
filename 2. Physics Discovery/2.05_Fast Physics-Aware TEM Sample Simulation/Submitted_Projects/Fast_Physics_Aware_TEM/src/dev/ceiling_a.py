"""Development only: is option A limited by our model or by the target's camera noise? Scores the twin's own noise-free image too."""
import json, os, sys, numpy as np
from pathlib import Path
from mlm3 import hrtem as h
from tem_twin3.multiscale import engine as E
from tem_twin3 import multiscale as ms
import hkframe as H, hkgen as G
G.TEXTURE = "procedural"; fs = sorted(Path(sys.argv[1]).glob("*.npz")); i, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
K = ("Cs_nm", "A1_nm", "phiA1", "A2_nm", "phiA2", "tau_mrad", "illum_rad", "delta_nm")
for f in fs[i::n]:
    z = np.load(f); m, L = json.loads(str(z["meta"])), json.loads(str(z["log"]))[1]; T = z["target"]; o = L["optics"]
    if T.std() < 0.0225: print("RESULT", f.stem, "vacuum"); continue
    e = E.Engine(ms.build(m["sample"])); R = e.image(o, L["c"], L["field"], 1024, rot_rad=np.radians(L["rot_deg"]), truth=False)["image"]
    P = H.generate_frame(H.description(m["sample"], *L["c"], o["df_nm"], 1024, L["field"] / 1024), {k: o[k] for k in K}, 3); pr = dict(input_meta=m, input=z["input"], target=T)
    a, b = h.score_case(R, pr), h.score_case(P, pr); k, fr = h.frc(R, T); _, fp = h.frc(P, T); _, fx = h.frc(P, R)
    print("RESULT %-26s twin noise-free: k %.2f score %+.2f | ours: k %.2f score %+.2f | ours vs noise-free: corr %.5f rms %.4f (signal %.3f) | first rings FRC twin %s ours %s ours-vs-twin %s" % (f.stem, a["k_solution"], a["improvement"], b["k_solution"], b["improvement"], np.corrcoef(P.ravel(), R.ravel())[0, 1], np.std(P - R), R.std(), fr[:4].round(2), fp[:4].round(2), fx[:4].round(2)), flush=True)
