"""Track T: radius RMSE of the tip network on blunting and fracture windows, to compare with track A's tip benchmark.

    conda run -n microhack python results/track_t/t2_radius_rmse.py <checkpoint.pt> [<checkpoint.pt> ...]

Track A's bar (track A page, benchmark (a), 2026-12-15): radius RMSE for classes 1-2, per scan over the lines after
the change, a constant 18 nm after the split: 9.93 nm (tune) / 11.54 nm (tune_sparse); 2 nm everywhere 18.73 / 18.06.
Here: per WINDOW (the 12 windows per scan of `copilot.learned.data`, every window after a blunting or fracture
change), effective radius max(R, plateau) of the apex head against the truth; tune from the training-data folder,
tune_sparse from `windows_v2` (version 2). Indicative only: windows sample the post-change lines unevenly (half
within 200 lines of the onset), and nothing is averaged per scan first.

Dense models get two more rows (`copilot.learned.radius`): `rmse_map`, the radius read from the drawn tip map, and
`rmse_map_fallback`, the same with 18 nm where the map still looks nominal (like the constant, it knows that the tip
changed). `gain_95` is the 95 % range, over scans, of rmse_map_fallback - rmse_const18 (negative = better).
Results are added to t2_radius_rmse.json under the run's folder name.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot.learned import data                                   # noqa: E402
from copilot.learned.radius import map_radius, FALLBACK_NM, UNINFORMED_NM   # noqa: E402
from copilot.learned.tipnet import build_model, effective_radius   # noqa: E402
from copilot.learned.train import Windows                          # noqa: E402

FOLDERS = {"tune": data.OUT, "tune_sparse": data.OUT.parent / "windows_v2"}


def gain_95(p, t, entry, n=2000):
    """95 % range of rmse(p) - rmse(18 nm), resampling whole scans."""
    u, scan = np.unique(entry, return_inverse=True)
    a, b, c = (np.bincount(scan, w) for w in ((p - t) ** 2, (18.0 - t) ** 2, np.ones(len(t))))
    k = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    d = np.sqrt(a[k].sum(1) / c[k].sum(1)) - np.sqrt(b[k].sum(1) / c[k].sum(1))
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


@torch.no_grad()
def rmse(checkpoint: str) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint, map_location=dev, weights_only=False)
    net = build_model(ck.get("config", {}).get("model", "lobes")).to(dev).eval()
    net.load_state_dict(ck["model"])
    out = {"step": ck.get("step")}
    for name, folder in FOLDERS.items():
        full = Windows(data.shards([name], folder))
        take = np.flatnonzero(np.isin(full.meta["cls"], (1, 2)))
        ds = Windows(data.shards([name], folder), take=take)
        pred, true, drawn = [], [], []
        for x, tip, relief, pixel, cls, radius in DataLoader(ds, batch_size=64, num_workers=2):
            o = net(x.to(dev), pixel.to(dev))
            pred.append(effective_radius(o["main"]).cpu())
            if "kernel" in o:
                drawn += [map_radius(k, float(q)) for k, q in zip(o["kernel"].cpu().numpy(), pixel)]
            true.append(radius)
        p, t = torch.cat(pred).numpy(), torch.cat(true).numpy()
        out[name] = {"n": int(len(t)), "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
                     "rmse_const18": float(np.sqrt(np.mean((18.0 - t) ** 2))),
                     "rmse_nominal2": float(np.sqrt(np.mean((2.0 - t) ** 2)))}
        if drawn:
            m = np.array(drawn)
            f = np.where(m < UNINFORMED_NM, FALLBACK_NM, m)
            out[name] |= {"rmse_map": float(np.sqrt(np.mean((m - t) ** 2))),
                          "rmse_map_fallback": float(np.sqrt(np.mean((f - t) ** 2))),
                          "share_fallback": float(np.mean(m < UNINFORMED_NM)),
                          "gain_95": gain_95(f, t, full.meta["entry"][take])}
    return out


if __name__ == "__main__":
    store = Path(__file__).with_suffix(".json")
    known = json.loads(store.read_text()) if store.is_file() else {}
    for c in sys.argv[1:]:
        r = known[Path(c).parent.name] = rmse(c)
        print(f"{Path(c).parent.name} step {r['step']}")
        for k in FOLDERS:
            print(f"  {k}: " + ", ".join(f"{a} {b if isinstance(b, (int, list)) else round(b, 3)}" for a, b in r[k].items()))
    store.write_text(json.dumps(known, indent=1))
