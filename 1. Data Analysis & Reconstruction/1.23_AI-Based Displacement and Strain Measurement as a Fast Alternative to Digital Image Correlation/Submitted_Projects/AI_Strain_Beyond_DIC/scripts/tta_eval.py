"""Does self-supervised test-time adaptation help?  Ground-truth check on synthetic pairs."""
import glob, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic.dic import phase_correlation  # noqa: E402
from aidic.net import RefineNet, refine  # noqa: E402
from aidic.tta import adapt  # noqa: E402

dev = "cuda"
net = RefineNet().to(dev)
net.load_state_dict(torch.load(ROOT / "models/refine_s0.pt", map_location=dev))
net.eval()
rows = []
for data, tag in [("data/synth/fem/shard_000.npz", "fem"), ("data/synth/test/shard_000.npz", "analytic")]:
    z = np.load(ROOT / data)
    idx = list(range(0, len(z["ref"]), max(1, len(z["ref"]) // 24)))[:24]
    for i in idx:
        ref, de, gt = z["ref"][i] / 255.0, z["def"][i] / 255.0, z["flow"][i]
        ok = (z["valid"][i] & ~z["disc"][i])[12:-12, 12:-12]
        dx, dy = phase_correlation(ref, de)
        init = np.zeros_like(gt, dtype=np.float32)
        init[0], init[1] = dx, dy

        def pred(n):
            with torch.no_grad():
                f, _ = refine(n, torch.as_tensor(ref, dtype=torch.float32, device=dev)[None],
                              torch.as_tensor(de, dtype=torch.float32, device=dev)[None],
                              torch.as_tensor(init, device=dev)[None], 3)
            return f[0].cpu().numpy()

        def rmse(f):
            e = np.sqrt(((f - gt) ** 2).sum(0))[12:-12, 12:-12]
            return float(np.sqrt(np.mean(e[ok] ** 2)))

        f0 = pred(net)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        n2 = adapt(net, ref, de, f0, steps=60)
        torch.cuda.synchronize(); t = time.perf_counter() - t0
        f1 = pred(n2)
        rows.append(dict(set=tag, kind=str(z["kind"][i]), rmse_before=rmse(f0), rmse_after=rmse(f1), tta_s=t))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df["ratio"] = df.rmse_after / df.rmse_before
df.to_csv(ROOT / "results/tables/tta.csv", index=False)
print(df.groupby("set")[["rmse_before", "rmse_after", "ratio", "tta_s"]].median().round(4).to_string())
print(df.groupby("kind")[["rmse_before", "rmse_after", "ratio"]].median().round(4).to_string())
