"""What the second track's input and target have in common, and what is reachable with which knowledge. One array task per specimen."""
import json, os, sys, time, numpy as np
from pathlib import Path
from mlm3 import hrtem as h2, hrtem_desc as hd
import hkgen as G
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); s = h2.SAMPLES[int(os.environ["SLURM_ARRAY_TASK_ID"])]; R = []
for _, x, y, q in h2.test_set(31, [s], 2):
    pr = h2.make_pair(s, x, y, seed=q); T, m = pr["target"], pr["input_meta"]; px = m["target_px_nm"]; h2._tems.clear()
    d = hd.describe(s, x, y, defocus_nm=m["defocus_nm"]); b = h2.baseline(pr["input"], m); bc = h2.baseline(pr["input_clean"], m)
    G.TEXTURE, G.TILE = "procedural", 64.0; t0 = time.time(); p64 = G.generate(d); t1 = time.time(); G.TILE = 128.0; p128 = G.generate(d); t2 = time.time()
    r = dict(sample=s, x=x, y=y, kmax=h2.k_max(m), t_target=pr["seconds"]["target"], t=t2 - t1, cls=(np.bincount(d["maps"]["cls"].ravel(), minlength=8) / 2**20).round(3).tolist())
    for n, p in (("input", b), ("input_clean", bc), ("meso660", d["meso_image"]), ("other_texture", p64), ("seed_texture", p128), ("target", T)):
        c = h2.score_case(p, pr); r[n] = dict(k=round(c["k_solution"], 2), imp=round(c["improvement"], 3), corr=round(float(np.corrcoef(np.ravel(p), T.ravel())[0, 1]), 4))
    R.append(r); print(json.dumps(r), flush=True)
(out / (s + ".json")).write_text(json.dumps(R))
