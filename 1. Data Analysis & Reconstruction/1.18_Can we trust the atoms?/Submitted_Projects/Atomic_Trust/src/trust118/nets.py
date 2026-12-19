"""Small U-Nets (GPU when available) with checkpoints, trained on dev-train scenes only.

* `sbd`  supervised denoiser: noisy variant -> clean base image of the same scene;
* `n2v`  Noise2Void (self-supervised blind-spot masking), uses the noisy images only;
* `heat` heatmap detector (separate track): noisy variant -> Gaussian heatmap of the
         reference columns; an ensemble of `n_ensemble` seeds gives an epistemic spread.

Resumption: weights, optimiser and step are checkpointed every 100 steps. Batches are drawn with
a step-dependent seed, so a resumed run yields the same model as an uninterrupted one.
"""

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import config
from .data import manifest, read_image


class UNet(nn.Module):
    """Three-level U-Net with batch normalisation."""

    def __init__(self, w=16, out_act=None):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.e1, self.e2, self.e3 = blk(1, w), blk(w, 2 * w), blk(2 * w, 4 * w)
        self.pool = nn.MaxPool2d(2)
        self.u2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2)
        self.d2 = blk(4 * w, 2 * w)
        self.u1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
        self.d1 = blk(2 * w, w)
        self.out = nn.Conv2d(w, 1, 1)
        self.out_act = out_act

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        y = self.out(d1)
        return torch.sigmoid(y) if self.out_act == "sigmoid" else y


def heatmap(xy, shape, sigma):
    """Max-composited Gaussian blobs centred on the reference columns."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    h = np.zeros(shape, np.float32)
    for x, y in xy:
        r0, r1 = max(int(y) - 6, 0), min(int(y) + 7, shape[0])
        c0, c1 = max(int(x) - 6, 0), min(int(x) + 7, shape[1])
        g = np.exp(-((xx[r0:r1, c0:c1] - x) ** 2 + (yy[r0:r1, c0:c1] - y) ** 2) / (2 * sigma ** 2))
        h[r0:r1, c0:c1] = np.maximum(h[r0:r1, c0:c1], g)
    return h


class TrainingSet:
    """Noisy variants of dev-train scenes, with their clean base and heatmap targets."""

    def __init__(self, ladder_dir, bases_file):
        df = manifest(ladder_dir, "dev-train")
        with np.load(bases_file, allow_pickle=False) as d:
            bases = dict(zip(d["group_id"].tolist(), d["clean"]))
        self.noisy, self.clean, self.heat = [], [], []
        for _, r in df.iterrows():
            img, xy = read_image(ladder_dir, r)
            self.noisy.append(img.astype(np.float32))
            self.clean.append(bases[r["group_id"]])
            self.heat.append(heatmap(xy, img.shape, config.NET["heat_sigma"]))
        self.groups = df.group_id.values

    def __len__(self):
        return len(self.noisy)


def _crop(rng, arrays, size):
    h, w = arrays[0].shape
    size = min(size, h, w) // 4 * 4
    r, c = int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
    return [a[r:r + size, c:c + size] for a in arrays]


def make_batch(kind, rng, ts, batch):
    xs, ys, ms = [], [], []
    for _ in range(batch):
        i = int(rng.integers(len(ts)))
        noisy, clean, heat = _crop(rng, [ts.noisy[i], ts.clean[i], ts.heat[i]], config.NET["patch"])
        lo, hi = np.percentile(noisy, [1, 99])
        xn = (noisy - lo) / max(hi - lo, 1e-12)
        k = int(rng.integers(4))
        if kind == "sbd":
            tgt = (clean - lo) / max(hi - lo, 1e-12)  # same affine map as the input
        elif kind == "heat":
            tgt = heat
        else:  # n2v: blind-spot masking, the target is the noisy image itself
            tgt = xn.copy()
            m = rng.random(xn.shape) < 0.02
            nb = np.roll(xn, shift=(int(rng.integers(-2, 3)), int(rng.integers(-2, 3))), axis=(0, 1))
            xn = np.where(m, nb, xn)
            ms.append(np.rot90(m, k))
        xs.append(np.rot90(xn, k))
        ys.append(np.rot90(tgt, k))

    def t(a):
        return torch.tensor(np.stack(a)[:, None].copy(), dtype=torch.float32)

    return t(xs), t(ys), (t(ms) if ms else None)


def train(kind, ts, out_dir, seed=0, steps=None, log_every=250):
    """Train (or resume) one network; return the path of its final weights."""
    steps = steps or config.NET["steps"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{kind}_{seed}.pt"
    if final.exists():
        return final
    ckpt = out_dir / f"{kind}_{seed}.ckpt"
    torch.manual_seed(seed)
    dev = config.device()
    net = UNet(config.NET["width"], "sigmoid" if kind == "heat" else None).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=config.NET["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    start = 0
    if ckpt.exists():
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["step"]
        print(f"resuming {kind}_{seed} at step {start}", flush=True)
    net.train()
    for step in range(start, steps):
        rng = np.random.default_rng(10_000_000 * (seed + 1) + step)
        x, y, m = make_batch(kind, rng, ts, config.NET["batch"])
        x, y = x.to(dev), y.to(dev)
        m = m.to(dev) if m is not None else None
        p = net(x)
        if kind == "n2v":
            loss = ((p - y) ** 2 * m).sum() / m.sum().clamp(min=1)
        elif kind == "heat":
            loss = ((1 + 9 * y) * (p - y) ** 2).mean()
        else:
            loss = (p - y).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0 or step + 1 == steps:
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step + 1}, tmp)
            os.replace(tmp, ckpt)
        if (step + 1) % log_every == 0:
            print(f"{kind}_{seed} step {step + 1}/{steps} loss {loss.item():.4f}", flush=True)
    torch.save(net.state_dict(), final)
    ckpt.unlink(missing_ok=True)
    return final


def load(kind, out_dir, seed=0, device="cpu"):
    net = UNet(config.NET["width"], "sigmoid" if kind == "heat" else None)
    net.load_state_dict(torch.load(Path(out_dir) / f"{kind}_{seed}.pt", map_location="cpu",
                                   weights_only=True))
    net.eval()
    return net.to(device)


@torch.no_grad()
def apply_batch(net, xs, multiple=4):
    """Run a network on a list of same-shape normalised images (reflect-padded to `multiple`)."""
    dev = next(net.parameters()).device
    h, w = xs[0].shape
    xp = np.stack([np.pad(x, ((0, (-h) % multiple), (0, (-w) % multiple)), mode="reflect") for x in xs])
    y = net(torch.tensor(xp[:, None], dtype=torch.float32, device=dev)).cpu().numpy()[:, 0]
    return [yi[:h, :w].astype(float) for yi in y]


def apply(net, x):
    """Run a network on one normalised image of any size."""
    return apply_batch(net, [x])[0]


def denoiser(kind, out_dir):
    net = load(kind, out_dir)
    return lambda x: apply(net, x)


def heat_peaks(hm, min_distance=3, radius=2, floor=0.05):
    """Local maxima of a heatmap above `floor`, refined by a weighted centroid in a disk.

    Local maxima keep touching columns apart, where connected components would merge them.
    Returns all candidates and their peak values; the keep threshold is applied at load time."""
    from scipy.ndimage import maximum_filter
    pk = (hm == maximum_filter(hm, size=2 * min_distance + 1)) & (hm > floor)
    rr, cc = np.nonzero(pk)
    if not len(rr):
        return np.empty((0, 2)), np.empty(0)
    h, w = hm.shape
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    disk = (yy ** 2 + xx ** 2) <= radius ** 2
    out = np.empty((len(rr), 2))
    for k, (r, c) in enumerate(zip(rr, cc)):
        r0, r1, c0, c1 = max(r - radius, 0), min(r + radius + 1, h), max(c - radius, 0), min(c + radius + 1, w)
        wgt = np.clip(hm[r0:r1, c0:c1] * disk[r0 - r + radius:r1 - r + radius,
                                              c0 - c + radius:c1 - c + radius], 0, None)
        gy, gx = np.mgrid[r0:r1, c0:c1]
        sw = wgt.sum()
        out[k] = (np.sum(wgt * gx) / sw, np.sum(wgt * gy) / sw) if sw > 0 else (c, r)
    return out, hm[rr, cc]


def heat_ensemble_batch(xs, nets_list):
    """Ensemble heatmaps for a batch of same-shape images -> one detection dict per image."""
    maps = np.stack([np.stack(apply_batch(n, xs)) for n in nets_list])  # members x batch x H x W
    return [heat_from_maps(maps[:, i], xs[i].shape) for i in range(len(xs))]


def heat_ensemble(x, nets_list):
    return heat_ensemble_batch([x], nets_list)[0]


def heat_from_maps(maps, shape):
    """Mean heatmap of the ensemble; per-candidate ensemble standard deviation."""
    m, s = maps.mean(0), maps.std(0)
    xy, peak = heat_peaks(m)
    if len(xy):
        r = np.clip(np.round(xy[:, 1]).astype(int), 0, shape[0] - 1)
        c = np.clip(np.round(xy[:, 0]).astype(int), 0, shape[1] - 1)
        spread = s[r, c]
    else:
        spread = np.empty(0)
    return dict(xy=xy, score=peak, spread=spread)
