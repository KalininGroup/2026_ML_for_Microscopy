"""07 · Learned enhancer: a supervised U-Net that maps a noisy image to an idealised column image.

Why: a learned denoiser carries a strong lattice prior, so it is the enhancer most likely to
hallucinate or erase columns. It is the positive control for our raw-data checks.

Training data: the organisers' optional 10,000-image synthetic training set (split "train"),
never the ladder validation/test scenes. Target = a Gaussian blob (sigma 1.5 px, peak 1) at every
reference column. 5% of training scenes are held out to pick the best epoch.

    python ours/07_unet.py train --data data/prepared/training --out outputs/ours/unet
    python ours/07_unet.py cache --model outputs/ours/unet/unet.pt --data data/prepared/ladder-500 \
        --data data/prepared/experimental --cache outputs/ours/unet_cache
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from atoms_challenge.data import read_manifest, read_sample

TARGET_SIGMA = 1.5


def normalise(image):
    lo, hi = np.percentile(image, [1, 99])
    return np.clip((image - lo) / max(hi - lo, 1e-12), -0.5, 3.0).astype(np.float32)


def render_target(shape, xy, sigma=TARGET_SIGMA):
    t = np.zeros(shape, np.float32)
    r = int(np.ceil(3 * sigma))
    h, w = shape
    for x, y in xy:
        c0, c1 = max(int(x) - r, 0), min(int(x) + r + 2, w)
        r0, r1 = max(int(y) - r, 0), min(int(y) + r + 2, h)
        if c0 >= c1 or r0 >= r1:
            continue
        yy, xx = np.mgrid[r0:r1, c0:c1]
        t[r0:r1, c0:c1] = np.maximum(t[r0:r1, c0:c1], np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)))
    return t


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, base=32, depth=4):
        super().__init__()
        ch = [base * 2**i for i in range(depth)]
        self.down = nn.ModuleList([Block(1 if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        self.mid = Block(ch[-1], ch[-1] * 2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i] * 2, ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([Block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for blk in self.down:
            x = blk(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


def pad16(x):
    """Reflect-pad a (N,1,H,W) tensor so H and W are multiples of 16; return padded tensor and crop."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    return F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x, (h, w)


def load_set(data, split):
    rows = read_manifest(data, split)
    X, Y, G = [], [], []
    for r in rows:
        img, xy = read_sample(data, r)
        if img.shape != (128, 128):      # the model trains on 128x128 frames; skip anything else
            continue
        X.append(normalise(img))
        Y.append(render_target(img.shape, xy))
        G.append(r["group_id"])
    return np.stack(X), np.stack(Y), np.array(G)


def train(data, out, epochs=30, batch=32, lr=1e-3, base=32, seed=0, max_minutes=90):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    X, Y, G = load_set(data, "train")
    groups = np.unique(G)
    held = set(rng.choice(groups, max(1, len(groups) // 20), replace=False))
    va = np.array([g in held for g in G])
    print(f"{len(X)} training images ({(~va).sum()} train / {va.sum()} held out), shape {X.shape[1:]}, "
          f"loaded in {time.time() - t0:.0f} s, device {dev}", flush=True)
    Xt, Yt = torch.from_numpy(X[~va])[:, None], torch.from_numpy(Y[~va])[:, None]
    Xv, Yv = torch.from_numpy(X[va])[:, None], torch.from_numpy(Y[va])[:, None]
    model = UNet(base=base).to(dev)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xt) / batch)))
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def loss_fn(p, y):
        return ((p - y) ** 2 * (1 + 4 * y)).mean()  # weight column pixels: they are sparse

    best, log = np.inf, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tl, nb = 0.0, 0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            x, y = Xt[idx].to(dev), Yt[idx].to(dev)
            k = int(rng.integers(4))                    # random rotation + flip (lattice-preserving)
            x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
            if rng.random() < 0.5:
                x, y = torch.flip(x, (3,)), torch.flip(y, (3,))
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl, nb = tl + loss.item(), nb + 1
        model.eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            vl = np.mean([loss_fn(model(Xv[i:i + 64].to(dev)), Yv[i:i + 64].to(dev)).item()
                          for i in range(0, len(Xv), 64)])
        log.append(dict(epoch=ep + 1, train_loss=tl / nb, val_loss=float(vl), minutes=(time.time() - t0) / 60))
        print(f"epoch {ep + 1:2d}/{epochs}  train {tl / nb:.5f}  held-out {vl:.5f}  ({(time.time() - t0) / 60:.1f} min)",
              flush=True)
        if vl < best:
            best = vl
            torch.save(dict(state=model.state_dict(), base=base, target_sigma=TARGET_SIGMA, epoch=ep + 1), out / "unet.pt")
        if (time.time() - t0) / 60 > max_minutes:
            print(f"stopping early: time budget of {max_minutes} min reached", flush=True)
            break
    json.dump(log, open(out / "train_log.json", "w"), indent=1)
    print(f"best held-out loss {best:.5f}; model saved to {out / 'unet.pt'}")


def load_model(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    model = UNet(base=ck["base"]).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    return model


@torch.no_grad()
def predict(model, images, dev, batch=64):
    """images: list of 2D arrays (raw) -> list of outputs in normalised units (same shapes)."""
    outs = []
    use_amp = dev == "cuda"
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        shapes = {im.shape for im in chunk}
        if len(shapes) > 1:  # mixed sizes: one at a time
            for im in chunk:
                outs += predict(model, [im], dev, 1)
            continue
        x = torch.from_numpy(np.stack([normalise(im) for im in chunk]))[:, None].to(dev)
        xp, (h, w) = pad16(x)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            y = model(xp)[..., :h, :w].float().cpu().numpy()[:, 0]
        outs += list(y)
    return outs


def cache(model_path, datasets, cache_dir):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(model_path, dev)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    for data in datasets:
        for split in ["train", "validation", "test"]:
            try:
                rows = read_manifest(data, split)
            except ValueError:  # this dataset has no such split
                continue
            for i in range(0, len(rows), 256):
                part = rows[i:i + 256]
                imgs = [read_sample(data, r)[0] for r in part]
                for r, y in zip(part, predict(model, imgs, dev)):
                    np.save(cache_dir / f"{r['image_id']}.npy", y.astype(np.float16))
                n += len(part)
            if rows:
                print(f"{data} / {split}: {len(rows)} images cached", flush=True)
    print(f"{n} images cached in {time.time() - t0:.0f} s -> {cache_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--base", type=int, default=32)
    t.add_argument("--max-minutes", type=float, default=90)
    c = sub.add_parser("cache")
    c.add_argument("--model", required=True)
    c.add_argument("--data", action="append", required=True)
    c.add_argument("--cache", required=True)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.data, a.out, a.epochs, a.batch, base=a.base, max_minutes=a.max_minutes)
    else:
        cache(a.model, a.data, a.cache)
