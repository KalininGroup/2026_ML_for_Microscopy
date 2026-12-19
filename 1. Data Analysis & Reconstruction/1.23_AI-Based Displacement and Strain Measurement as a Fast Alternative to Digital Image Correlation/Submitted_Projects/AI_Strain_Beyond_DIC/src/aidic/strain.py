"""Strain from displacement fields with a common operator for every method.

All methods are compared on the *same* regular grid with the same local least-squares plane fit
(a 'virtual strain gauge' of `win` x `win` grid points), which is what most DIC packages do
(e.g. Ncorr's strain window).  NaNs (invalid points) are ignored by the masked fit.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _masked_plane_fit_grad(f: torch.Tensor, mask: torch.Tensor, win: int, spacing: float):
    """d f / dx and d f / dy by weighted least-squares plane fit in a win x win window.
    f, mask: (H,W).  Returns gx, gy (H,W) with NaN where the fit is ill-posed."""
    r = win // 2
    dev, dt = f.device, torch.float64
    c = torch.arange(-r, r + 1, device=dev, dtype=dt) * spacing
    Y, X = torch.meshgrid(c, c, indexing="ij")
    ones = torch.ones_like(X)
    kern = torch.stack([ones, X, Y, X * X, X * Y, Y * Y])[:, None]  # (6,1,k,k)
    m = mask.to(dt)[None, None]
    fm = torch.where(mask, f.to(dt), torch.zeros((), dtype=dt, device=dev))[None, None]
    # correlation (conv2d is correlation) -> moments relative to the window centre
    Mm = F.conv2d(F.pad(m, (r, r, r, r)), kern)[0]          # (6,H,W): S1,Sx,Sy,Sxx,Sxy,Syy
    Mf = F.conv2d(F.pad(fm, (r, r, r, r)), kern[:3])[0]     # (3,H,W): Sf, Sxf, Syf
    S1, Sx, Sy, Sxx, Sxy, Syy = Mm
    A = torch.stack([torch.stack([S1, Sx, Sy], -1), torch.stack([Sx, Sxx, Sxy], -1),
                     torch.stack([Sy, Sxy, Syy], -1)], -2)  # (H,W,3,3)
    b = Mf.permute(1, 2, 0)[..., None]
    det = torch.linalg.det(A)
    ok = (S1 >= max(3, 0.5 * win * win)) & (det.abs() > 1e-9)
    A = torch.where(ok[..., None, None], A, torch.eye(3, dtype=dt, device=dev).expand_as(A))
    sol = torch.linalg.solve(A, b)[..., 0]
    gx = torch.where(ok, sol[..., 1], torch.full_like(S1, float("nan")))
    gy = torch.where(ok, sol[..., 2], torch.full_like(S1, float("nan")))
    return gx.float(), gy.float()


def strain_on_grid(u: np.ndarray, v: np.ndarray, spacing: float = 1.0, win: int = 5,
                   mask: np.ndarray | None = None) -> dict:
    """Small-strain tensor from gridded displacements (pixels).  Returns dict of numpy arrays."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ut = torch.as_tensor(np.asarray(u, dtype=np.float64), device=dev)
    vt = torch.as_tensor(np.asarray(v, dtype=np.float64), device=dev)
    m = torch.isfinite(ut) & torch.isfinite(vt)
    if mask is not None:
        m &= torch.as_tensor(mask, device=dev)
    ux, uy = _masked_plane_fit_grad(ut, m, win, spacing)
    vx, vy = _masked_plane_fit_grad(vt, m, win, spacing)
    exx, eyy, exy = ux, vy, 0.5 * (uy + vx)
    out = dict(exx=exx, eyy=eyy, exy=exy, rot=0.5 * (vx - uy))
    out = {k: t.cpu().numpy() for k, t in out.items()}
    out.update(derived(out["exx"], out["eyy"], out["exy"]))
    return out


def derived(exx, eyy, exy):
    """Principal strains and von Mises equivalent strain (in-plane, incompressible ezz)."""
    c = 0.5 * (exx + eyy)
    r = np.sqrt((0.5 * (exx - eyy)) ** 2 + exy ** 2)
    e1, e2 = c + r, c - r
    ezz = -(exx + eyy)
    evm = np.sqrt(2.0 / 3.0 * (exx ** 2 + eyy ** 2 + ezz ** 2 + 2 * exy ** 2))
    return dict(e1=e1, e2=e2, evm=evm)


def true_strain_dense(flow: np.ndarray) -> dict:
    """Pointwise small strain of a dense ground-truth field by central differences."""
    u, v = flow
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    return dict(exx=ux, eyy=vy, exy=0.5 * (uy + vx))
