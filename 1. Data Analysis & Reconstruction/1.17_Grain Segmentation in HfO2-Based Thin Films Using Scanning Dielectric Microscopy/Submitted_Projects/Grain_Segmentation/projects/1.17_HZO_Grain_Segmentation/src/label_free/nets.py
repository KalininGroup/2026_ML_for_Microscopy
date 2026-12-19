"""Small U-Net (3 levels, widths 16/32/64) and CPU training loops for:
  R3  structured blind-spot denoising (StructN2V-style; self-supervised, single scans; mask = 5 x 1 px segment along the fast axis)
  R4  SPIDER-inspired Noise2Noise on lag-corrected Forward/Backward pairs (self-supervised; an ADAPTATION, not a reproduction of
      Pan & Scheuring 2026: no minimum projection, no hysteresis fit, prediction = average of both direction outputs, tiny data)
  S7  boundary prediction trained ONLY on generated synthetic masks (synthetic-supervised; no real labels)
Images are normalised per image: (x - mean) / SCALE_NM. Flips are used as augmentation; rotations are not (fast axis preserved).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

SCALE_NM = 0.5


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin=1, cout=1, w=(16, 32, 64), residual=True):
        super().__init__()
        self.residual = residual
        self.e1, self.e2, self.e3 = _block(cin, w[0]), _block(w[0], w[1]), _block(w[1], w[2])
        self.u2, self.d2 = nn.ConvTranspose2d(w[2], w[1], 2, 2), _block(2 * w[1], w[1])
        self.u1, self.d1 = nn.ConvTranspose2d(w[1], w[0], 2, 2), _block(2 * w[0], w[0])
        self.head = nn.Conv2d(w[0], cout, 1)

    def forward(self, x):
        a = self.e1(x); b = self.e2(Fn.max_pool2d(a, 2)); c = self.e3(Fn.max_pool2d(b, 2))
        y = self.d2(torch.cat([self.u2(c), b], 1)); y = self.d1(torch.cat([self.u1(y), a], 1))
        y = self.head(y)
        return x[:, :1] + y if self.residual else y


def norm(img):
    m = float(img.mean())
    return (img - m) / SCALE_NM, m


def _crop(rng, arrs, p):
    h, w = arrs[0].shape
    y, x = rng.integers(0, h - p + 1), rng.integers(0, w - p + 1)
    out = [a[y:y + p, x:x + p] for a in arrs]
    if rng.random() < 0.5:
        out = [a[:, ::-1] for a in out]
    if rng.random() < 0.5:
        out = [a[::-1] for a in out]
    return [np.ascontiguousarray(a) for a in out]


def _t(batch):
    return torch.from_numpy(np.stack(batch)[:, None].astype(np.float32))


def train_n2n(pairs, iters=2500, batch=32, patch=64, seed=0, lr=1e-3, log=None, val_pairs=None):
    """pairs: list of (F_c, B_c) lag-corrected arrays in nm. Input one direction, target the other (both orders)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    P = [(norm(f)[0], (b - f.mean()) / SCALE_NM) for f, b in pairs]          # same offset for both members of a pair
    net = UNet(); opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time(); hist = []
    for it in range(iters):
        xs, ys = [], []
        for _ in range(batch):
            f, b = P[rng.integers(len(P))]
            cf, cb = _crop(rng, [f, b], patch)
            if rng.random() < 0.5:
                xs.append(cf); ys.append(cb)
            else:
                xs.append(cb); ys.append(cf)
        loss = Fn.mse_loss(net(_t(xs)), _t(ys))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 250 == 0 or it == iters - 1:
            hist.append((it, float(loss.detach()), time.time() - t0))
            if log: log(f"n2n it {it} loss {float(loss):.4f} {time.time() - t0:.0f}s")
    net.eval()
    return net, hist


def structured_mask(rng, p, frac=0.02, half=2):
    """Centres and the 5 x 1 (fast-axis) blind segments around them."""
    n = max(1, int(frac * p * p))
    ys, xs = rng.integers(0, p, n), rng.integers(0, p, n)
    return ys, xs, half


def train_structn2v(images, iters=2500, batch=32, patch=64, seed=0, lr=1e-3, log=None):
    """images: list of single scans (nm). Blind segment = centre +-2 px along x replaced by random pixels of the patch;
    loss only at the centres (the network cannot see the centre or its fast-axis neighbours)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    I = [norm(a)[0] for a in images]
    net = UNet(); opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time(); hist = []
    for it in range(iters):
        xs, ys, ms = [], [], []
        for _ in range(batch):
            (c,) = _crop(rng, [I[rng.integers(len(I))]], patch)
            inp = c.copy(); mask = np.zeros_like(c)
            cy, cx, h = structured_mask(rng, patch)
            for dx in range(-h, h + 1):
                xx = np.clip(cx + dx, 0, patch - 1)
                inp[cy, xx] = c[rng.integers(0, patch, cy.size), rng.integers(0, patch, cy.size)]
            mask[cy, cx] = 1
            xs.append(inp); ys.append(c); ms.append(mask)
        out = net(_t(xs)); m = _t(ms)
        loss = ((out - _t(ys)) ** 2 * m).sum() / m.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 250 == 0 or it == iters - 1:
            hist.append((it, float(loss.detach()), time.time() - t0))
            if log: log(f"sn2v it {it} loss {float(loss):.4f} {time.time() - t0:.0f}s")
    net.eval()
    return net, hist


def predict(nets, img):
    """Whole-image inference (fully convolutional; replaces the 64 px / 0.2 overlap tiling). Ensemble = mean of members."""
    x, m = norm(img)
    with torch.inference_mode():
        outs = [n(torch.from_numpy(x[None, None].astype(np.float32)))[0, 0].numpy() for n in nets]
    return np.mean(outs, 0) * SCALE_NM + m


def r4_reconstruct(nets, fc, bc):
    """Average of the two direction predictions (SPIDER's minimum projection deliberately not used)."""
    return (predict(nets, fc) + predict(nets, bc)) / 2


def train_boundary_unet(sample_fn, iters=2000, batch=16, patch=96, seed=0, lr=1e-3, log=None):
    """S7: sample_fn(rng) -> (image_nm, boundary_mask). Synthetic-supervised boundary logits (BCE, positive weight 3)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = UNet(residual=False); opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    pool = [sample_fn(rng) for _ in range(64)]
    t0 = time.time(); hist = []
    for it in range(iters):
        if it % 50 == 0 and it:
            pool[rng.integers(len(pool))] = sample_fn(rng)                 # refresh the pool with new generated samples
        xs, ys = [], []
        for _ in range(batch):
            img, bnd = pool[rng.integers(len(pool))]
            ci, cb = _crop(rng, [norm(img)[0], bnd.astype(np.float32)], patch)
            xs.append(ci); ys.append(cb)
        loss = Fn.binary_cross_entropy_with_logits(net(_t(xs)), _t(ys), pos_weight=torch.tensor(3.0))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 250 == 0 or it == iters - 1:
            hist.append((it, float(loss.detach()), time.time() - t0))
            if log: log(f"s7 it {it} loss {float(loss):.4f} {time.time() - t0:.0f}s")
    net.eval()
    return net, hist


def boundary_prob(net, img):
    x, _ = norm(img)
    with torch.inference_mode():
        return torch.sigmoid(net(torch.from_numpy(x[None, None].astype(np.float32))))[0, 0].numpy()
