"""Second stage of the paper height model: a shallow U-Net at the full frame resolution that corrects the coarse
height (paper_net.py, at 196 nm / 98 nm) near the fibre silhouettes, where the coarse map is a blurred step. Inputs:
paper_feat.refine_inputs (image, coarse height, stereo heights); output: coarse + residual.
usage: paper_refine.py TASK [epochs]"""
import sys, glob, time, math, numpy as np
from pathlib import Path
import torch, torch.nn as nn
from paper_net import UNet, predict, offset_free_mse
from paper_feat import task_features, refine_inputs, PREP, ZSCALE

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "scratch" / "train"
FIELD_MM = 1003.4
MAG = {"S2-c": 5000.0, "S2-d": 20000.0}


class Refine(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.net = UNet(cin, ch=(24, 48, 96, 128))

    def forward(self, x):
        return x[:, 1] + self.net(x)


def load_coarse(task, dev):
    feat_ch = 1 + 2 * 2
    m = UNet(feat_ch).to(dev)
    m.load_state_dict(torch.load(HERE / f"paper_unet_{task}.pt", map_location=dev))
    return m


def cache(task, dev):
    px = FIELD_MM * 1e-3 / MAG[task] / 2048 * 1e6
    coarse = load_coarse(task, dev)
    for f in sorted(glob.glob(str(TRAIN / f"{task}_*.npz"))):
        out = TRAIN / ("ref_" + Path(f).name)
        if out.exists():
            continue
        d = np.load(f); ex = {}
        x = task_features(task, d["tilt_0"], d["hts"], {float(t): d["tilt_%g" % t] for t in d["tilts"]}, d["hts"],
                          float(d["angle"]), px, extra=ex)
        z = predict(coarse, x, dev) * ZSCALE
        r = refine_inputs(ex["image"], z, ex["stereo"])
        ht = -(d["wd_true"].astype(np.float64) - d["wd_offset"] - d["WD0"]) * 1e6
        np.savez_compressed(out, x=r.astype(np.float16), y=(ht / ZSCALE).astype(np.float16))
        print(out.name, flush=True)


if __name__ == "__main__":
    task = sys.argv[1]; epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache(task, dev)
    X, Y = [], []
    for f in sorted(glob.glob(str(TRAIN / f"ref_{task}_*.npz"))):
        d = np.load(f); X.append(d["x"]); Y.append(d["y"])
    nval = max(2, len(X) // 10)
    Xt, Yt, Xv, Yv = X[nval:], Y[nval:], X[:nval], Y[:nval]
    print(task, "refine: train", len(Xt), "val", len(Xv), flush=True)
    torch.manual_seed(0); rng = np.random.default_rng(1)
    model = Refine(X[0].shape[0]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    S, B, steps = 256, 8, 150
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * steps)

    def rms_of(x, y):
        model.eval()
        with torch.no_grad():
            p = predict(model, x.astype(np.float32), dev)
        e = p - y.astype(np.float32); e -= e.mean()
        c = x[1].astype(np.float32) - y.astype(np.float32); c -= c.mean()
        return math.sqrt((e ** 2).mean()) * ZSCALE, math.sqrt((c ** 2).mean()) * ZSCALE
    for ep in range(epochs):
        model.train(); t0 = time.time(); tl = 0.0
        for it in range(steps):
            xb, yb = [], []
            for _ in range(B):
                k = rng.integers(len(Xt)); x, y = Xt[k], Yt[k]
                i = rng.integers(0, x.shape[1] - S + 1); j = rng.integers(0, x.shape[2] - S + 1)
                xc, yc = x[:, i:i + S, j:j + S], y[i:i + S, j:j + S]
                if rng.random() < 0.5: xc, yc = xc[:, ::-1], yc[::-1]
                if rng.random() < 0.5: xc, yc = xc[:, :, ::-1], yc[:, ::-1]
                if rng.random() < 0.5: xc, yc = xc.transpose(0, 2, 1), yc.T
                xb.append(np.ascontiguousarray(xc, np.float32)); yb.append(np.ascontiguousarray(yc, np.float32))
            xb = torch.from_numpy(np.stack(xb)).to(dev); yb = torch.from_numpy(np.stack(yb)).to(dev)
            loss = offset_free_mse(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        r = [rms_of(x, y) for x, y in zip(Xv, Yv)]
        print("epoch %d loss rms %.2f um  val rms refined / coarse: %s  %.0f s" % (ep, math.sqrt(tl / steps) * ZSCALE,
              " ".join("%.2f/%.2f" % v for v in r), time.time() - t0), flush=True)
        torch.save(model.state_dict(), HERE / f"paper_refine_{task}.pt")
