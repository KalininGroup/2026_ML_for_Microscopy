"""A small U-Net that turns the paper inputs (paper_feat.features: image, stereo heights and their validity) into a
height map; trained on practice seeds (collect_train.py) with an offset-free squared error, as the score.
usage: paper_net.py TASK [epochs] [output file name]"""
import sys, glob, time, math, numpy as np
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "scratch" / "train"


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin, ch=(32, 64, 128, 256, 256)):
        super().__init__()
        self.down = nn.ModuleList()
        c = cin
        for o in ch:
            self.down.append(conv(c, o)); c = o
        self.up = nn.ModuleList()
        for o in reversed(ch[:-1]):
            self.up.append(conv(c + o, o)); c = o
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        skips = []
        for k, m in enumerate(self.down):
            x = m(x)
            if k < len(self.down) - 1:
                skips.append(x); x = F.max_pool2d(x, 2)
        for m in self.up:
            s = skips.pop()
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = m(torch.cat([x, s], 1))
        return self.out(x)[:, 0]


def offset_free_mse(pred, tgt):
    e = (pred - tgt).flatten(1)
    e = e - e.mean(1, keepdim=True)
    return (e ** 2).mean()


def predict(model, feat, dev, pad=32, tta=False):
    """Whole-map inference (C, H, W) -> (H, W), padded to a multiple of 16; ``tta``: mean over the 4 flips."""
    if tta:
        ys = []
        for fy in (False, True):
            for fx in (False, True):
                x = feat[:, ::-1] if fy else feat
                x = x[:, :, ::-1] if fx else x
                y = predict(model, np.ascontiguousarray(x), dev, pad)
                y = y[::-1] if fy else y
                ys.append(y[:, ::-1] if fx else y)
        return np.mean(ys, 0)
    C, H, W = feat.shape
    Hp, Wp = int(math.ceil((H + 2 * pad) / 16) * 16), int(math.ceil((W + 2 * pad) / 16) * 16)
    x = np.pad(feat, ((0, 0), (pad, Hp - H - pad), (pad, Wp - W - pad)), mode="reflect")
    model.eval()
    with torch.no_grad():
        y = model(torch.from_numpy(x[None]).to(dev)).cpu().numpy()[0]
    return y[pad:pad + H, pad:pad + W]


def load_set(task):
    X, Y = [], []
    for f in sorted(glob.glob(str(TRAIN / f"feat_{task}_*.npz"))):
        d = np.load(f); X.append(d["x"]); Y.append(d["y"])
    return X, Y


if __name__ == "__main__":
    task = sys.argv[1]; epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    out = HERE / (sys.argv[3] if len(sys.argv) > 3 else f"paper_unet_{task}.pt")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    X, Y = load_set(task)
    nval = max(2, len(X) // 10)
    Xt, Yt, Xv, Yv = X[nval:], Y[nval:], X[:nval], Y[:nval]
    print(task, "train fields", len(Xt), "val", len(Xv), "input", X[0].shape, flush=True)
    torch.manual_seed(0); rng = np.random.default_rng(0)
    model = UNet(X[0].shape[0]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    S, B, steps = 256, 8, 150
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps)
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
                xb.append(np.ascontiguousarray(xc)); yb.append(np.ascontiguousarray(yc))
            xb = torch.from_numpy(np.stack(xb)).to(dev); yb = torch.from_numpy(np.stack(yb)).to(dev)
            loss = offset_free_mse(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        # validation: whole fields, RMS in um (offset-free)
        from paper_feat import ZSCALE
        r = []
        for x, y in zip(Xv, Yv):
            e = predict(model, x, dev) - y; e -= e.mean(); r.append(math.sqrt((e ** 2).mean()) * ZSCALE)
        print("epoch %d loss %.4f (rms %.2f um) val rms %s um  %.0f s" % (ep, tl / steps, math.sqrt(tl / steps) * ZSCALE,
              " ".join("%.2f" % v for v in r), time.time() - t0), flush=True)
        torch.save(model.state_dict(), out)
