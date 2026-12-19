"""Track T: weights-only copies of t3_doubletip/best.pt (float32, float16) and how far their answers differ."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.learned import data
from copilot.learned.infer import TipEstimator
from copilot.learned.radius import map_radius
src = data.DATA / "learned/runs/t3_doubletip/best.pt"
ck = torch.load(src, map_location="cpu", weights_only=False)
print({k: type(v).__name__ for k, v in ck.items()}, {str(v.dtype) for v in ck["model"].values()}, f"{src.stat().st_size/1e6:.1f} MB")
paths = {}
for tag in ("fp32", "fp16"):
    m = {k: (v.half() if tag == "fp16" and v.is_floating_point() else v) for k, v in ck["model"].items()}
    paths[tag] = src.with_name(f"t3_doubletip_{tag}.pt")
    torch.save({"model": m, "step": ck["step"], "config": {"model": ck["config"]["model"]}}, paths[tag])
    torch.load(paths[tag], weights_only=True)
    print(tag, f"{paths[tag].stat().st_size/1e6:.1f} MB, loads with weights_only=True")
a = TipEstimator(src); b = {t: TipEstimator(p) for t, p in paths.items()}
npz = data.shards(["tune"])[0]; X = data.open_windows(npz); px = np.load(npz)["pixel"]
for t, e in b.items():
    dk = dr = dc = 0
    for i in range(0, 200, 2):
        x = np.asarray(X[i:i+2], np.float32); p = float(px[i])
        if px[i+1] != p: continue
        u, v = a.run(x, p), e.run(x, p)
        near = u["kernel"] > -60
        dk = max(dk, np.abs(u["kernel"]-v["kernel"])[near].max()); dc = max(dc, np.abs(u["cls"]-v["cls"]).max())
        dr = max(dr, *(abs(map_radius(u["kernel"][j], p)-map_radius(v["kernel"][j], p)) for j in (0, 1)))
    print(t, f"max difference: map {dk:.2g} nm (top 60 nm), class prob {dc:.2g}, radius {dr:.2g} nm")
