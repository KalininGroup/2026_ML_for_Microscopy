"""Runtime per frame on the real 2048x1536 BMP pair, measured on an otherwise idle machine.
Median of `reps` warm runs (the first call of every method is discarded as warm-up)."""
import argparse, glob, os, platform, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic import flow as oflow  # noqa: E402
from aidic.data import feature_mask, load_pair, preprocess  # noqa: E402
from aidic.dic import SubsetDIC  # noqa: E402
from aidic.net import Predictor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pair", default="bmp_x2500")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--cpu_reps", type=int, default=1)
ap.add_argument("--skip_dic", action="store_true", help="reuse DIC rows of an existing timing.csv")
a = ap.parse_args()

ref8, de8 = load_pair(a.pair)
ref, de, _ = preprocess(ref8, de8)
roi = feature_mask(ref8)
H, W = ref.shape
models = sorted(glob.glob(str(ROOT / "models" / "refine_s[0-9].pt")))
raft = oflow.RAFT(large=True)
ens = Predictor(models, n_iter=3)
one = Predictor(models[:1], n_iter=3)
one2 = Predictor(models[:1], n_iter=2)
rows = []


def bench(name, fn, reps, note=""):
    fn()  # warm-up
    ts = []
    for _ in range(reps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    rows.append(dict(method=name, time_ms=1000 * float(np.median(ts)), note=note))
    print(rows[-1], flush=True)


old = pd.read_csv(ROOT / "results/tables/timing.csv") if a.skip_dic else None
if a.skip_dic:
    rows += old[old.method.str.startswith("DIC")][["method", "time_ms", "note"]].to_dict("records")
for sub, step in ([] if a.skip_dic else [(41, 10), (31, 5)]):
    d = SubsetDIC(subset=sub, step=step, search=8, device="cuda")
    npts = d.grid(H, W)[0].size
    bench(f"DIC IC-GN GPU (subset {sub}, step {step})", lambda: d.run(ref, de, roi=roi), a.reps, f"{npts} points")
if not a.skip_dic:
    d = SubsetDIC(subset=41, step=10, search=8, device="cpu")
    npts = d.grid(H, W)[0].size
    t0 = time.perf_counter(); d.run(ref, de, roi=roi); t1 = time.perf_counter()
    rows.append(dict(method="DIC IC-GN CPU (subset 41, step 10)", time_ms=1000 * (t1 - t0),
                     note=f"{npts} points, {torch.get_num_threads()} threads, vectorised torch"))
    print(rows[-1], flush=True)
bench("Farneback (CPU)", lambda: oflow.farneback(ref, de), a.reps, "dense")
bench("DIS (CPU)", lambda: oflow.dis(ref, de), a.reps, "dense")
bench("RAFT large (pretrained)", lambda: raft(ref, de), a.reps, "dense, 768 px tiles")
bench("RefineNet x1, 2 iters", lambda: one2(ref, de), a.reps, "dense")
bench("RefineNet x1, 3 iters", lambda: one(ref, de), a.reps, "dense")
bench("RefineNet x3, 3 iters", lambda: ens(ref, de), a.reps, "dense + ensemble sigma")
f_r = raft(ref, de)[0]
bench("RAFT + RefineNet x3", lambda: ens(ref, de, init=raft(ref, de)[0]), a.reps, "dense, RAFT init")
pyr = Predictor(models, pyramid=True)
bench("RefineNet x3, pyramid", lambda: pyr(ref, de), a.reps, "dense, coarse-to-fine 3+2 it")
df = pd.DataFrame(rows)
df["frame"] = f"{a.pair} {W}x{H}"
df["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
df["cpu"] = platform.processor()
df.to_csv(ROOT / "results/tables/timing.csv", index=False)
print(df.to_string())
