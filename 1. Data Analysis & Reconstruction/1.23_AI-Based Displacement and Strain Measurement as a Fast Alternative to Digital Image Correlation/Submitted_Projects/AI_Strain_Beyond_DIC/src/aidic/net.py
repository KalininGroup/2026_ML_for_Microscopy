"""Small residual-refinement network for sub-pixel displacement ('RefineNet').

Given the reference image and the deformed image warped back with the current displacement
estimate, the network predicts the residual displacement (du, dv) and the log-scale of a
Laplace distribution (per-pixel aleatoric uncertainty).  Applied iteratively, it behaves like a
learned, dense, fully parallel Gauss-Newton step -- the DIC idea, but for every pixel at once.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .interp import prefilter, sample


def _norm(img: torch.Tensor) -> torch.Tensor:
    """Per-image zero-mean / unit-std normalisation (robust to brightness & contrast)."""
    m = img.mean(dim=(-2, -1), keepdim=True)
    s = img.std(dim=(-2, -1), keepdim=True) + 1e-6
    return (img - m) / s


def block(cin, cout, stride=1, dil=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, padding=dil, dilation=dil), nn.LeakyReLU(0.1, True),
                         nn.Conv2d(cout, cout, 3, 1, padding=1), nn.LeakyReLU(0.1, True))


class RefineNet(nn.Module):
    def __init__(self, c=(32, 48, 64, 96)):
        super().__init__()
        self.e1 = block(3, c[0])
        self.e2 = block(c[0], c[1], 2)
        self.e3 = block(c[1], c[2], 2)
        self.e4 = nn.Sequential(block(c[2], c[3], 2), block(c[3], c[3], dil=2), block(c[3], c[3], dil=4))
        self.d3 = block(c[3] + c[2], c[2])
        self.d2 = block(c[2] + c[1], c[1])
        self.d1 = block(c[1] + c[0], c[0])
        self.head = nn.Conv2d(c[0], 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, ref_n, warped_n):
        x = torch.cat([ref_n, warped_n, ref_n - warped_n], 1)
        H, W = x.shape[-2:]
        ph, pw = (-H) % 8, (-W) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([up(e4, e3), e3], 1))
        d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        out = self.head(d1)[..., :H, :W]
        return out[:, :2], out[:, 2:3]   # residual flow (px), log Laplace scale


def refine(net: RefineNet, ref: torch.Tensor, deff: torch.Tensor, init: torch.Tensor, n_iter: int = 3,
           amp: bool = True, return_all: bool = False):
    """ref, deff: (B,H,W) float; init: (B,2,H,W).  Returns flow (B,2,H,W), logb (B,1,H,W)."""
    B, H, W = ref.shape
    coef = prefilter(deff)
    yy, xx = torch.meshgrid(torch.arange(H, device=ref.device, dtype=torch.float32),
                            torch.arange(W, device=ref.device, dtype=torch.float32), indexing="ij")
    ref_n = _norm(ref)[:, None]
    flow = init
    outs = []
    logb = None
    for k in range(n_iter):
        warped = sample(coef, xx + flow[:, 0], yy + flow[:, 1])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and ref.is_cuda):
            d, logb = net(ref_n, _norm(warped)[:, None])
        flow = flow + d.float()
        logb = logb.float()
        outs.append((flow, logb))
    return outs if return_all else (flow, logb)


def refine_pyramid(net, ref, deff, init, n_coarse=3, n_fine=2):
    """Two-level coarse-to-fine refinement: half resolution first (noise / 2, capture range x 2),
    then full resolution.  ref, deff: (B,H,W); init: (B,2,H,W)."""
    B, H, W = ref.shape
    h, w = H // 2, W // 2
    r2 = F.interpolate(ref[:, None], size=(h, w), mode="area")[:, 0]
    d2 = F.interpolate(deff[:, None], size=(h, w), mode="area")[:, 0]
    i2 = F.interpolate(init, size=(h, w), mode="area") / 2
    f2, _ = refine(net, r2, d2, i2, n_coarse)
    f1 = F.interpolate(f2 * 2, size=(H, W), mode="bilinear", align_corners=False)
    return refine(net, ref, deff, f1, n_fine)


class Predictor:
    """Inference wrapper: global shift init (phase correlation) or a given init, tiled for big frames,
    optional ensemble of several RefineNets (mean flow, spread as epistemic uncertainty)."""

    def __init__(self, paths: list[str], device="cuda", n_iter=4, pyramid: bool = False):
        self.nets = []
        for p in paths:
            n = RefineNet().to(device)
            n.load_state_dict(torch.load(p, map_location=device))
            n.eval()
            self.nets.append(n)
        self.device, self.n_iter, self.pyramid = device, n_iter, pyramid

    def _refine(self, net, a, b, i):
        if self.pyramid:
            return refine_pyramid(net, a, b, i)
        return refine(net, a, b, i, self.n_iter)

    @torch.no_grad()
    def __call__(self, ref: np.ndarray, deff: np.ndarray, init: np.ndarray | None = None, tile: int = 1024,
                 overlap: int = 64):
        dev = self.device
        a = torch.as_tensor(np.asarray(ref, np.float32), device=dev)
        b = torch.as_tensor(np.asarray(deff, np.float32), device=dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        H, W = a.shape
        if init is None:
            from .dic import phase_correlation
            dx, dy = phase_correlation(np.asarray(ref, np.float64), np.asarray(deff, np.float64))
            init_t = torch.zeros(2, H, W, device=dev)
            init_t[0], init_t[1] = dx, dy
        else:
            init_t = torch.as_tensor(np.asarray(init, np.float32), device=dev)
        flows, logbs = [], []
        for net in self.nets:
            f, lb = self._tiled(net, a, b, init_t, tile, overlap)
            flows.append(f)
            logbs.append(lb)
        F_ = torch.stack(flows)
        flow = F_.mean(0)
        # aleatoric: Laplace scale b -> std sqrt(2) b ; epistemic: ensemble spread
        sig_a = (np.sqrt(2) * torch.exp(torch.stack(logbs))).mean(0)[0]
        sig_e = F_.std(0).norm(dim=0) if len(self.nets) > 1 else torch.zeros_like(sig_a)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return flow.cpu().numpy(), sig_a.cpu().numpy(), sig_e.cpu().numpy(), dt

    def _tiled(self, net, a, b, init, tile, overlap, margin=96):
        """Tiled inference with context: every tile is processed with `margin` extra pixels on each
        side (so that warping by large displacements still finds image data) and only its centre is
        kept.  No blending seams."""
        H, W = a.shape
        if H * W <= tile * tile * 1.6:
            f, lb = self._refine(net, a[None], b[None], init[None])
            return f[0], lb[0]
        flow = torch.zeros(2, H, W, device=a.device)
        lbs = torch.zeros(1, H, W, device=a.device)
        for y0 in range(0, H, tile):
            for x0 in range(0, W, tile):
                y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
                ya, xa = max(0, y0 - margin), max(0, x0 - margin)
                yb, xb = min(H, y1 + margin), min(W, x1 + margin)
                f, lb = self._refine(net, a[None, ya:yb, xa:xb], b[None, ya:yb, xa:xb], init[None, :, ya:yb, xa:xb])
                # deformed-image coordinates must be global: the crop of b starts at (xa, ya) as does a,
                # so local displacements are identical to global ones.
                flow[:, y0:y1, x0:x1] = f[0, :, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
                lbs[:, y0:y1, x0:x1] = lb[0, :, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
        return flow, lbs
