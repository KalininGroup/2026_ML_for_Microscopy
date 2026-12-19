"""Cubic B-spline interpolation in PyTorch (CPU/GPU).

Keys bicubic convolution (torch grid_sample 'bicubic') has a systematic sub-pixel bias of a few
hundredths of a pixel on sharp textures -- exactly the regime DIC cares about.  Interpolating
with a prefiltered cubic B-spline reduces that bias by an order of magnitude.
"""
from __future__ import annotations

import math

import torch


def prefilter(img: torch.Tensor) -> torch.Tensor:
    """Cubic B-spline coefficients of a (...,H,W) image (mirror boundary, exact via FFT)."""
    H, W = img.shape[-2:]
    x = torch.cat([img, img.flip(-1)], -1)
    x = torch.cat([x, x.flip(-2)], -2)
    X = torch.fft.rfft2(x.double() if img.dtype == torch.float64 else x.float())
    wy = 2 * math.pi * torch.fft.fftfreq(2 * H, device=img.device)
    wx = 2 * math.pi * torch.fft.rfftfreq(2 * W, device=img.device)
    By = (4 + 2 * torch.cos(wy)) / 6
    Bx = (4 + 2 * torch.cos(wx)) / 6
    c = torch.fft.irfft2(X / (By[:, None] * Bx[None, :]), s=(2 * H, 2 * W))
    return c[..., :H, :W].to(img.dtype).contiguous()


def _w(t):
    t2, t3 = t * t, t * t * t
    return ((1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6)


def sample(coef: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Evaluate the B-spline with coefficients `coef` (H,W) or (B,H,W) at pixel coordinates
    x (cols), y (rows).  For batched coef, x/y must have a leading batch dim B.
    Coordinates outside the image are clamped to the border."""
    H, W = coef.shape[-2:]
    x = x.clamp(0, W - 1)
    y = y.clamp(0, H - 1)
    x0 = torch.floor(x)
    y0 = torch.floor(y)
    wx = _w(x - x0)
    wy = _w(y - y0)
    x0 = x0.long()
    y0 = y0.long()
    flat = coef.reshape(-1)
    if coef.dim() == 3:
        B = coef.shape[0]
        boff = (torch.arange(B, device=coef.device) * (H * W)).view(B, *([1] * (x.dim() - 1)))
    else:
        boff = 0
    out = torch.zeros_like(x)
    for j in range(4):
        yi = (y0 + j - 1).clamp(0, H - 1) * W + boff
        acc = torch.zeros_like(x)
        for i in range(4):
            xi = (x0 + i - 1).clamp(0, W - 1)
            acc = acc + wx[i] * flat[yi + xi]
        out = out + wy[j] * acc
    return out


def warp_image(img: torch.Tensor, flow: torch.Tensor, coef: torch.Tensor | None = None) -> torch.Tensor:
    """Backward-warp an image: out(x) = img(x + flow(x)).
    img (H,W) with flow (2,H,W), or img (B,H,W) with flow (B,2,H,W)."""
    H, W = img.shape[-2:]
    if coef is None:
        coef = prefilter(img)
    yy, xx = torch.meshgrid(torch.arange(H, device=img.device, dtype=torch.float32),
                            torch.arange(W, device=img.device, dtype=torch.float32), indexing="ij")
    return sample(coef, xx + flow[..., 0, :, :], yy + flow[..., 1, :, :])
