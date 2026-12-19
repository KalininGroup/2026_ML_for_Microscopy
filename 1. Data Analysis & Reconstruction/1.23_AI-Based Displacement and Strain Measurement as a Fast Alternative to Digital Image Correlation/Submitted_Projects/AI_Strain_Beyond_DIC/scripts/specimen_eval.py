"""Specimen-specific fine-tuning: base RefineNet (s0) vs the same net fine-tuned for 8 min on
synthetic warps of the TIF reference image (available before the test starts)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic.dic import phase_correlation  # noqa: E402
from aidic.net import RefineNet, refine  # noqa: E402

dev = "cuda"
nets = {}
for k, p in [("base (s0)", "models/refine_s0.pt"), ("specimen-tuned", "models/specimen_tif.pt")]:
    n = RefineNet().to(dev)
    n.load_state_dict(torch.load(ROOT / p, map_location=dev))
    nets[k] = n.eval()
rows = []
for data, tag in [("data/synth/test/shard_000.npz", "analytic"), ("data/synth/fem/shard_000.npz", "fem")]:
    z = np.load(ROOT / data)
    for i in range(len(z["ref"])):
        ref, de, gt = z["ref"][i] / 255.0, z["def"][i] / 255.0, z["flow"][i]
        ok = (z["valid"][i] & ~z["disc"][i])[12:-12, 12:-12]
        dx, dy = phase_correlation(ref, de)
        init = np.zeros_like(gt, dtype=np.float32)
        init[0], init[1] = dx, dy
        for k, n in nets.items():
            with torch.no_grad():
                f, _ = refine(n, torch.as_tensor(ref, dtype=torch.float32, device=dev)[None],
                              torch.as_tensor(de, dtype=torch.float32, device=dev)[None],
                              torch.as_tensor(init, device=dev)[None], 3)
            e = np.sqrt(((f[0].cpu().numpy() - gt) ** 2).sum(0))[12:-12, 12:-12]
            rows.append(dict(set=tag, tex=str(z["tex"][i]), kind=str(z["kind"][i]), model=k,
                             rmse_px=float(np.sqrt(np.mean(e[ok] ** 2)))))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/tables/specimen_finetune.csv", index=False)
t = df.pivot_table(index=["set", "tex"], columns="model", values="rmse_px", aggfunc="median")
t["change_%"] = 100 * (t["specimen-tuned"] / t["base (s0)"] - 1)
print(t.round(4).to_string())
t.to_csv(ROOT / "results/tables/specimen_summary.csv")
