"""Track T: store t3_doubletip's dense kernels for the blunting/fracture windows (radius reader study)."""
import sys
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.learned import data
from copilot.learned.tipnet import build_model, packed_to_render, render
from copilot.learned.train import Windows

if __name__ == "__main__":
    out = Path(sys.argv[1])
    ck = torch.load(data.DATA / "learned/runs/t3_doubletip/best.pt", map_location="cuda", weights_only=False)
    net = build_model(ck["config"]["model"]).cuda().eval()
    net.load_state_dict(ck["model"])
    print("step", ck["step"])
    for name, folder in {"tune": data.OUT, "tune_sparse": data.OUT.parent / "windows_v2"}.items():
        paths = data.shards([name], folder)
        take = np.flatnonzero(np.isin(Windows(paths).meta["cls"], (1, 2)))
        ds = Windows(paths, take=take)
        r = {k: [] for k in ("kernel", "true_kernel", "main", "log_err", "probs", "ptp")}
        with torch.no_grad():
            for x, tip, relief, pixel, cls, radius in DataLoader(ds, batch_size=64, num_workers=2):
                o = net(x.cuda(), pixel.cuda())
                r["kernel"].append(o["kernel"].cpu().numpy())
                r["true_kernel"].append(render(*packed_to_render(tip.double()), pixel.double()).numpy().astype(np.float32))
                r["main"].append(o["main"].cpu().numpy())
                r["log_err"].append(o["log_err"].cpu().numpy())
                r["probs"].append(o["cls"].softmax(1).cpu().numpy())
                r["ptp"].append((x.flatten(1).quantile(.999, 1) - x.flatten(1).quantile(.001, 1)).numpy())
        m = {k: ds.meta[k][take] for k in ("tip", "relief", "cls", "radius", "line", "onset", "pixel", "entry")}
        np.savez(out / f"{name}.npz", **{k: np.concatenate(v) for k, v in r.items()}, **m)
        print(name, len(take), flush=True)
