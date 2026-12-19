"""Effect of small white noise on the score of finished predictions: python dith.py TAG FRAME ..."""
import sys, os, pickle, numpy as np
from pathlib import Path
from mlm3 import hrtem_desc as hd
H = Path(os.environ["HK"], "data")
for f in sys.argv[2:]:
    c = pickle.loads((H / "cache" / (f + ".pkl")).read_bytes()); T, d = c["truth"], c["desc"]; p = np.load(H / sys.argv[1] / (f + ".npy")); r = []
    for s in [float(v) for v in os.environ.get('LEV', '0 1e-5 1e-4 3e-4 1e-3 2e-3 4e-3').split()]:
        q = hd.score_frame(p + (s * np.random.default_rng(1).standard_normal(p.shape)).astype(np.float32), T, d); r.append("%g: %.3f (S %.1f)" % (s, q["score"], q["seam_statistic"]))
    print("%-27s err %.1e  " % (f, np.std(p - T)), "  ".join(r), flush=True)
