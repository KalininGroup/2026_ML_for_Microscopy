"""Reference frames for development: description (pickled) and multislice truth of hd.test_set(seed) frames.

    python make_cache.py OUT SEED [SEED ...]       one SLURM array task per (sample, seed)
"""
import os, pickle, sys, time
from pathlib import Path
import numpy as np
from mlm3 import hrtem_desc as hd

out = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2:]]
jobs = [(s, q) for q in seeds for s in range(len(hd.SAMPLES))]
t, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
out.mkdir(parents=True, exist_ok=True)
for k, q in jobs[t::n]:
    s = hd.SAMPLES[k]
    f = out / ("%s_%d.pkl" % (s, q))
    if f.exists():
        continue
    # the full 17-specimen draw, so that seed 2026 gives exactly the frames of the official command line
    _, x, y, ss, df = hd.test_set(q)[k]
    t0 = time.time(); d = hd.describe(s, x, y, specimen_seed=ss, defocus_nm=df); t1 = time.time()
    T = hd.render_truth(d); t2 = time.time()
    tmp = f.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(dict(desc=d, truth=T, t_meso=t1 - t0, t_truth=t2 - t1))); tmp.rename(f)
    print(s, q, "describe %.0f s  multislice %.0f s" % (t1 - t0, t2 - t1), flush=True)
