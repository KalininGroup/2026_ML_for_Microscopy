"""Reproduce the official Baseline on a split and write a CSV (id,theta,eps,w0w1)."""
import argparse, csv, time
import cascade_hunters as ch
from cascade_hunters.baseline import Baseline

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--sims", default=None, help="directory with inputs/*.npz (simulations)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
b = Baseline()
if a.sims:
    import numpy as np
    from pathlib import Path
    files = sorted(Path(a.sims, "inputs").glob("*.npz"))
    items = [(p.stem, np.load(p)) for p in files]
    get = lambda it: (it[0], it[1]["didv"].astype(float), it[1]["gate"].astype(float))
else:
    items = ch.pseudo_ids(a.split)
    get = lambda pid: (pid, ch.load_pseudo(pid, a.split)["didv"], ch.load_pseudo(pid, a.split)["gate"])
ids = items
with open(a.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "theta", "eps", "w0w1"])
    for it in ids:
        pid, didv, gate = get(it)
        r = b.predict(didv, gate)
        w.writerow([pid, r["theta"], r["eps"], r["w0w1"]])
print(f"{len(ids)} rows -> {a.out} in {time.time()-t0:.1f}s")
