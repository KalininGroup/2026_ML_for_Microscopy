"""Development only: pairs through the running twin with the log of their true imaging parameters. One array task per specimen."""
import json, os, sys, time, numpy as np
from pathlib import Path
from mlm3 import hrtem as h
out = Path(sys.argv[1]); seed = int(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); tw = h.source(port=int(os.environ["TWPORT"])); assert tw.backend == "edmore"
for s in ([h.SAMPLES[int(os.environ["SLURM_ARRAY_TASK_ID"])]] if "SLURM_ARRAY_TASK_ID" in os.environ else sys.argv[3:]):
    for k, (_, x, y, q) in enumerate(h.test_set(seed, [s], 2)):
        p = tw.make_pair(s, x, y, seed=q); L = [json.loads(l) for l in open(os.environ["TWLOG"])]; L = [l for l in L if l["n"] == 1024][-2:]
        np.savez(out / ("%s_%d_%d.npz" % (s, seed, k)), input=p["input"], target=p["target"], meta=json.dumps(p["input_meta"]), log=json.dumps(L))
        for l in L: print(s, (x, y), "field %.1f centre off (%.2f, %.2f) rot %.3f k3 %.2e ks %.2e lod %s %s df %.2f A1 %.2f tilt %s A2 %.0f" % (l["field"], l["c"][0] - x, l["c"][1] - y, l["rot_deg"], l["k3"], l["ks"], l["lod"], l["window"], l["optics"]["df_nm"], l["optics"]["A1_nm"], np.round(l["optics"]["tau_mrad"], 3), l["optics"].get("A2_nm", 0)), flush=True)
print(json.dumps(L[-1]["optics"])[:1500])
