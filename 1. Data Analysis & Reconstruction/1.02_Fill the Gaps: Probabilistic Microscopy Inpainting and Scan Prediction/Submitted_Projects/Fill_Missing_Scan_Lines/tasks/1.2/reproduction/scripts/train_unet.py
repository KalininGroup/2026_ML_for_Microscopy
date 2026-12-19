#!/usr/bin/env python3
"""Train the residual U-Net from scratch on the train split with organizer masks.

Usage: python scripts/train_unet.py [--steps 20000] [--out models/unet.pt] [--seed 0]
Validation during training uses the calib split only (never dev / heldout).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fillgaps import data, masks, unet  # noqa: E402
from fillgaps.masks import scar  # noqa: E402

BAND = lambda g: [("lines", {"n_lines": int(g.integers(1, 5)), "thickness": int(g.integers(3, 50)),
                             "orientation": "horizontal", "relative": False})]
BLOB = lambda g: [("blobs", {"n_blobs": int(g.integers(3, 30)), "size_range": (3, int(g.integers(6, 28))), "relative": False})]
ROWS = lambda g: [("random_rows", {"fraction": float(g.uniform(0.05, 0.9))})]
REG = lambda g: [("regular_rows", {"interval": int(g.integers(2, 13)), "offset": int(g.integers(0, 2)), "keep_every": True})]
LAKE = lambda g: [("lakes", {"n_lakes": int(g.integers(1, 12)), "size_range": (int(g.integers(10, 40)), int(g.integers(60, 400))),
                             "roughness": float(g.uniform(0.2, 0.8))})]


def random_mask(shape, g):
    """Organizer masks only: half from the organizer's own random sampler (all 11 drawable types),
    half from row / band / patch families with pixel-scale sizes matching these small frames."""
    for _ in range(20):
        u = g.random()
        if u < 0.35:
            specs = scar.random_specs(g, k=(1, 2))
        else:
            specs = [ROWS, REG, BAND, BAND, BLOB, LAKE][int(g.integers(6))](g)
        m = scar.make_mask(shape, specs, seed=int(g.integers(2 ** 32)))
        if 0.02 <= m.mean() <= 0.92:
            return m
    return m


class DS(torch.utils.data.IterableDataset):
    def __init__(self, names, seed, fill="bridge2d"):
        self.names, self.seed, self.fill = names, seed, fill

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        g = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            img = data.load(self.names[int(g.integers(len(self.names)))])
            if g.random() < 0.5:
                img = img[:, ::-1]
            if g.random() < 0.5:
                img = img[::-1]
            H, W = img.shape
            ch, cw = 192, 192
            y0, x0 = int(g.integers(H - ch + 1)), int(g.integers(W - cw + 1))
            # masks are drawn at full-frame size, then cropped, so feature sizes match evaluation
            m = random_mask((H, W), g)[y0:y0 + ch, x0:x0 + cw]
            img = np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw])
            if not m.any() or m.all() or img[~m].std() == 0:
                continue
            x, fill, raw, mu, sd = unet.featurize(np.where(m, np.nan, img), m, self.fill)
            tgt = ((img - fill) / sd).astype(np.float32)
            yield torch.from_numpy(x), torch.from_numpy(tgt)[None], torch.from_numpy(m)[None]


def loss_fn(out, tgt, m):
    """Mean head: per-sample MSE relative to the MSE of the untouched bridge2d fill (zero residual), so
    every sample counts by its relative improvement (the organizer score is a mean of per-image PSNR).
    Scale head: Gaussian NLL of the detached residual, so it cannot trade accuracy for a wider std."""
    mu, logs = out[:, :1], out[:, 1:].clamp(-12, 6)
    n = m.sum((1, 2, 3)).clamp(min=1)
    mse = (((tgt - mu) ** 2) * m).sum((1, 2, 3)) / n
    mse0 = ((tgt ** 2) * m).sum((1, 2, 3)) / n
    rel = (mse / (mse0 + 1e-4)).mean()
    r2 = ((tgt - mu) ** 2).detach()
    nll = ((0.5 * r2 * torch.exp(-2 * logs) + logs) * m).sum() / m.sum()
    return rel + 0.1 * nll, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", default="models/unet.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fill", default="bridge2d", choices=["bridge2d", "structured"],
                    help="classical reconstruction the network refines")
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    names = [r["name"] for r in data.images("train")]
    dl = torch.utils.data.DataLoader(DS(names, a.seed, a.fill), batch_size=a.batch, num_workers=a.workers)
    arch = dict(cin=3, base=a.base, depth=4)
    net = unet.UNet(**arch).cuda()
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    # fixed calib validation set (organizer masks, base seed 7)
    val = []
    for r in data.images("calib"):
        g = data.load(r["name"])
        for mid in ("rows25", "band20", "torn", "blobs"):
            m = masks.make(mid, r["name"], g.shape, base=7)
            if m.any() and not m.all():
                val.append((g, m))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = open(out.with_suffix(".log"), "w")
    t0, run = time.time(), 0.0
    for step, (x, tgt, m) in enumerate(dl, 1):
        x, tgt, m = x.cuda(), tgt.cuda(), m.cuda().float()
        loss, rel = loss_fn(net(x), tgt, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * rel.item() if step > 1 else rel.item()
        if step % 1000 == 0 or step == a.steps:
            torch.save(dict(model=net.state_dict(), arch=arch, fill=a.fill, step=step, seed=a.seed, train_names=names), out)
            rec = unet.Reconstructor(out, device="cuda")
            gain = []
            for g, m_ in val:
                o = np.where(m_, np.nan, g)
                r1, _ = rec(o, m_)
                r0, _ = (unet.recon.structured if a.fill == "structured" else unet.recon.bridge2d)(o, m_)
                gain.append(10 * np.log10(((g - r0)[m_] ** 2).mean() / max(((g - r1)[m_] ** 2).mean(), 1e-9)))
            msg = dict(step=step, rel_mse=round(run, 4), calib_gain_dB_vs_fill=round(float(np.mean(gain)), 3),
                       sec=round(time.time() - t0))
            print(json.dumps(msg), flush=True)
            log.write(json.dumps(msg) + "\n")
            log.flush()
            net.train()
        if step >= a.steps:
            break


if __name__ == "__main__":
    main()
