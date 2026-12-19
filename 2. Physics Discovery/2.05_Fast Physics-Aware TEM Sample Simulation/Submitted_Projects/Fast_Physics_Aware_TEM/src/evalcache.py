"""Score a solution on cached reference frames: python evalcache.py MODULE OUT [sample_seed ...]; one array task per frame."""
import importlib, json, os, pickle, sys, time, traceback
from pathlib import Path
import numpy as np
from mlm3 import hrtem_desc as hd
mod, out = importlib.import_module(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
fs = sorted(Path(os.environ["HK"], "data/cache").glob("*.pkl"))
if len(sys.argv) > 3: fs = [f for f in fs if any(f.stem.startswith(a) for a in sys.argv[3:])]
t, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
for f in fs[t::n]:
    c = pickle.loads(f.read_bytes()); d, T = c["desc"], c["truth"]
    r = dict(frame=f.stem, sample=d["sample"], t_truth=round(c["t_truth"], 1))
    try:
        t0 = time.time(); p = mod.generate(d); r["t"] = round(time.time() - t0, 1)
        s = hd.score_frame(p, T, d); m = d["meso_image"]
        ks = []
        for a, b, z in hd._windows(d, {2, 4, 6, 7}):
            q = (slice(a, a + z), slice(b, b + z))
            ks.append([round(hd.resolution(im[q], T[q], hd.PX_NM), 2) for im in (m, p)])
        r.update(score=s["score"], obj=s["objects"], amo=s["amorphous"], seam=s["seam_statistic"], k=ks, kmax=s["k_max"],
                 corr=[float(np.corrcoef(i.ravel(), T.ravel())[0, 1]) for i in (m, p)], rms=float(np.std(p - T) / T.std()),
                 mean=[float(T.mean()), float(p.mean())], perfect=hd.score_frame(T, T, d)["score"])
        np.save(out / (f.stem + ".npy"), p)
    except Exception:
        r["error"] = traceback.format_exc()
    (out / (f.stem + ".json")).write_text(json.dumps(r)); print(json.dumps(r), flush=True)
