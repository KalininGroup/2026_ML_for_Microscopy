"""Self-supervised test-time adaptation (TTA) of RefineNet on the very image pair being measured.

No ground truth: minimise the photometric mismatch between the reference and the back-warped
deformed image (Charbonnier on normalised intensities and their gradients) plus a weak
second-order smoothness prior.  Only the decoder + head are adapted.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from .interp import prefilter, sample
from .net import _norm, refine


def _charb(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps)


def adapt(net, ref: np.ndarray, deff: np.ndarray, init: np.ndarray, steps: int = 60, crop: int = 192,
          bs: int = 4, lr: float = 2e-5, lam_smooth: float = 0.5, seed: int = 0):
    dev = next(net.parameters()).device
    net = copy.deepcopy(net)
    net.train()
    for n, p in net.named_parameters():
        p.requires_grad = n.startswith(("d1", "d2", "d3", "head"))
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    a = torch.as_tensor(np.asarray(ref, np.float32), device=dev)
    b = torch.as_tensor(np.asarray(deff, np.float32), device=dev)
    i0 = torch.as_tensor(np.asarray(init, np.float32), device=dev)
    H, W = a.shape
    crop = min(crop, H, W)
    g = np.random.default_rng(seed)
    B0 = 8
    for _ in range(steps):
        ys = g.integers(0, H - crop + 1, bs)
        xs = g.integers(0, W - crop + 1, bs)
        R = torch.stack([a[y:y + crop, x:x + crop] for y, x in zip(ys, xs)])
        D = torch.stack([b[y:y + crop, x:x + crop] for y, x in zip(ys, xs)])
        I = torch.stack([i0[:, y:y + crop, x:x + crop] for y, x in zip(ys, xs)])
        flow, _ = refine(net, R, D, I, n_iter=2)
        coef = prefilter(D)
        yy, xx = torch.meshgrid(torch.arange(crop, device=dev, dtype=torch.float32),
                                torch.arange(crop, device=dev, dtype=torch.float32), indexing="ij")
        wp = sample(coef, xx + flow[:, 0], yy + flow[:, 1])
        r, w = _norm(R), _norm(wp)
        sl = (slice(None), slice(B0, -B0), slice(B0, -B0))
        lp = _charb(r - w)[sl].mean()
        gr = lambda t: (t[:, :, 1:] - t[:, :, :-1], t[:, 1:, :] - t[:, :-1, :])
        (rx, ry), (wx, wy) = gr(r), gr(w)
        lg = _charb(rx - wx)[sl].mean() + _charb(ry - wy)[sl].mean()
        # second-order smoothness (allows affine fields for free)
        fxx = flow[..., :, 2:] - 2 * flow[..., :, 1:-1] + flow[..., :, :-2]
        fyy = flow[..., 2:, :] - 2 * flow[..., 1:-1, :] + flow[..., :-2, :]
        ls = _charb(fxx).mean() + _charb(fyy).mean()
        loss = lp + lg + lam_smooth * ls
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net
