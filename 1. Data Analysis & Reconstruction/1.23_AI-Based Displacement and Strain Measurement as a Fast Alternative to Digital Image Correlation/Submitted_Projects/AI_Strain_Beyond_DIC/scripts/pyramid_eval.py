"""Plain 3-iteration refinement vs 2-level coarse-to-fine pyramid: synthetic (vs truth) and real (vs DIC)."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic.net import Predictor  # noqa: E402
from aidic import flow as oflow  # noqa: E402
from aidic.data import load_pair, preprocess  # noqa: E402

m = sorted(glob.glob(str(ROOT / "models/refine_s[0-9].pt")))
P = {"plain (3 it)": Predictor(m, n_iter=3), "pyramid (3+2 it)": Predictor(m, pyramid=True)}
rows = []
for data, tag in [("data/synth/test/shard_000.npz", "synthetic"), ("data/synth/fem/shard_000.npz", "fem")]:
    z = np.load(ROOT / data)
    for i in range(0, len(z["ref"]), 3):
        ok = (z["valid"][i] & ~z["disc"][i])[12:-12, 12:-12]
        for k, p in P.items():
            f, _, _, _ = p(z["ref"][i] / 255.0, z["def"][i] / 255.0)
            e = np.sqrt(((f - z["flow"][i]) ** 2).sum(0))[12:-12, 12:-12]
            rows.append(dict(set=tag, variant=k, init="global", err_px=float(np.sqrt(np.mean(e[ok] ** 2)))))
raft = oflow.RAFT()
for name in ["bmp_x2500", "tif_x1000"]:
    zr = np.load(ROOT / f"results/real/{name}.npz")
    r8, d8 = load_pair(name)
    ref, de, _ = preprocess(r8, d8)
    xs, ys, dic = zr["xs"], zr["ys"], zr["dic"]
    ok = np.isfinite(dic).all(0) & (zr["dic_z"] > 0.9)
    fr = raft(ref, de)[0]
    for k, p in P.items():
        for init_name, init in [("global", None), ("RAFT", fr)]:
            f, _, _, t = p(ref, de, init=init)
            d = np.sqrt(((f[:, ys, xs] - dic) ** 2).sum(0))[ok]
            rows.append(dict(set=name, variant=k, init=init_name, err_px=float(np.median(d)), p90=float(np.percentile(d, 90)), time_s=t))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/tables/pyramid_eval.csv", index=False)
print(df.groupby(["set", "init", "variant"])[["err_px"] + (["p90", "time_s"] if "p90" in df else [])].median().round(4).to_string())
