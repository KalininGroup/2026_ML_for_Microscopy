"""Classical local subset DIC: integer ZNCC search + IC-GN with a first-order (affine) shape
function and bicubic interpolation (Pan et al. 2013 style ZNSSD IC-GN).

Fully vectorised over all subsets with PyTorch so the same code runs on CPU (the 'classical'
reference) and on GPU (to show how much of the speed gap is implementation, not method).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .interp import prefilter, sample as bsample


@dataclass
class DICResult:
    xs: np.ndarray      # (ny,nx) grid x coordinates (pixel columns)
    ys: np.ndarray      # (ny,nx) grid y coordinates
    u: np.ndarray       # (ny,nx) displacement x (px), NaN if invalid
    v: np.ndarray
    zncc: np.ndarray    # final ZNCC (1 = perfect)
    iters: np.ndarray
    grad: np.ndarray    # (4,ny,nx) shape-function gradients ux, uy, vx, vy
    time_s: float
    step: int
    subset: int


def phase_correlation(a, b, device: str | None = None) -> tuple[float, float]:
    """Global integer translation (dx,dy) such that b(x + d) ~ a(x).  Hann-windowed phase
    correlation in PyTorch (GPU if available): a few ms for a 3-Mpx frame."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    A = torch.as_tensor(np.asarray(a, np.float32), device=dev)
    B = torch.as_tensor(np.asarray(b, np.float32), device=dev)
    H, W = A.shape
    win = torch.hann_window(H, periodic=False, device=dev)[:, None] * torch.hann_window(W, periodic=False, device=dev)[None]
    FA = torch.fft.rfft2((A - A.mean()) * win)
    FB = torch.fft.rfft2((B - B.mean()) * win)
    R = torch.conj(FA) * FB
    r = torch.fft.irfft2(R / (R.abs() + 1e-12), s=(H, W))
    k = int(torch.argmax(r))
    iy, ix = divmod(k, W)
    dy = iy if iy <= H // 2 else iy - H
    dx = ix if ix <= W // 2 else ix - W
    return float(dx), float(dy)


class SubsetDIC:
    def __init__(self, subset: int = 31, step: int = 10, search: int = 5, max_iter: int = 20,
                 tol: float = 1e-3, device: str = "cpu", zncc_min: float = 0.6, chunk: int = 4096):
        assert subset % 2 == 1
        self.M = subset // 2
        self.subset, self.step, self.search = subset, step, search
        self.max_iter, self.tol, self.device, self.zncc_min = max_iter, tol, device, zncc_min
        self.chunk = chunk

    def grid(self, H, W, margin=None):
        m = self.M + self.search + 2 if margin is None else margin
        xs = np.arange(m, W - m, self.step)
        ys = np.arange(m, H - m, self.step)
        return np.meshgrid(xs, ys)

    @torch.no_grad()
    def run(self, ref: np.ndarray, deff: np.ndarray, roi: np.ndarray | None = None,
            init: np.ndarray | None = None, global_init: bool = True) -> DICResult:
        """ref, deff: 2-D arrays (any range).  roi: bool mask on the reference.
        init: optional dense initial guess (2,H,W) in pixels."""
        dev = self.device
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        H, W = ref.shape
        f = torch.as_tensor(np.ascontiguousarray(ref), dtype=torch.float32, device=dev)
        g = torch.as_tensor(np.ascontiguousarray(deff), dtype=torch.float32, device=dev)
        XS, YS = self.grid(H, W)
        ny, nx = XS.shape
        keep = np.ones(XS.shape, bool)
        if roi is not None:
            keep = roi[YS, XS]
        px = torch.as_tensor(XS[keep], dtype=torch.float32, device=dev)
        py = torch.as_tensor(YS[keep], dtype=torch.float32, device=dev)
        P = px.numel()
        M = self.M
        r = torch.arange(-M, M + 1, device=dev, dtype=torch.float32)
        dyy, dxx = torch.meshgrid(r, r, indexing="ij")
        dx, dy = dxx.flatten(), dyy.flatten()  # (N,)

        # ---------------- initial guess ----------------
        if init is not None:
            u0 = torch.as_tensor(init[0][YS[keep], XS[keep]], dtype=torch.float32, device=dev)
            v0 = torch.as_tensor(init[1][YS[keep], XS[keep]], dtype=torch.float32, device=dev)
        elif global_init:
            gdx, gdy = phase_correlation(ref.astype(np.float64), deff.astype(np.float64))
            u0 = torch.full((P,), gdx, device=dev)
            v0 = torch.full((P,), gdy, device=dev)
        else:
            u0 = torch.zeros(P, device=dev)
            v0 = torch.zeros(P, device=dev)
        u0, v0 = torch.round(u0), torch.round(v0)

        # gradients and B-spline coefficients are shared by all chunks
        fx_img = torch.zeros_like(f)
        fy_img = torch.zeros_like(f)
        fx_img[:, 1:-1] = 0.5 * (f[:, 2:] - f[:, :-2])
        fy_img[1:-1, :] = 0.5 * (f[2:, :] - f[:-2, :])
        gco = prefilter(g)  # cubic B-spline coefficients of the deformed image
        Wall, zall, itall = [], [], []
        for c0 in range(0, P, self.chunk):
            sl = slice(c0, c0 + self.chunk)
            Wc, zc, ic = self._solve(f, g, gco, fx_img, fy_img, px[sl], py[sl], u0[sl], v0[sl], dx, dy, H, W, M)
            Wall.append(Wc); zall.append(zc); itall.append(ic)
        if P == 0:  # no point to evaluate (e.g. empty ROI)
            Wm = torch.zeros(0, 3, 3, device=dev)
            zn = torch.zeros(0, device=dev)
            iters = torch.zeros(0, device=dev)
        else:
            Wm, zn, iters = torch.cat(Wall), torch.cat(zall), torch.cat(itall)
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        def scatter(vals):
            out = np.full((ny, nx), np.nan, np.float32)
            out[keep] = vals.detach().cpu().numpy()
            return out

        u = scatter(Wm[:, 0, 2])
        v = scatter(Wm[:, 1, 2])
        z = scatter(zn)
        bad = ~(z >= self.zncc_min)
        u[bad] = np.nan
        v[bad] = np.nan
        grad = np.stack([scatter(Wm[:, 0, 0] - 1), scatter(Wm[:, 0, 1]), scatter(Wm[:, 1, 0]), scatter(Wm[:, 1, 1] - 1)])
        return DICResult(XS, YS, u, v, z, scatter(iters), grad, t1 - t0, self.step, self.subset)

    def _solve(self, f, g, gco, fx_img, fy_img, px, py, u0, v0, dx, dy, H, W, M):
        """Integer ZNCC search + IC-GN for one chunk of points."""
        dev = f.device
        P = px.numel()
        # reference subsets (integer positions)
        ix = (px[:, None] + dx[None]).long().clamp(0, W - 1)
        iy = (py[:, None] + dy[None]).long().clamp(0, H - 1)
        fs = f[iy, ix]                                    # (P,N)
        fm = fs.mean(1, keepdim=True)
        fc = fs - fm
        fn = torch.sqrt((fc ** 2).sum(1, keepdim=True)) + 1e-9

        # integer ZNCC search around the initial guess
        S = self.search
        best = torch.full((P,), -2.0, device=dev)
        bu, bv = u0.clone(), v0.clone()
        for sy in range(-S, S + 1):
            for sx in range(-S, S + 1):
                jx = (ix + (u0 + sx).long()[:, None]).clamp(0, W - 1)
                jy = (iy + (v0 + sy).long()[:, None]).clamp(0, H - 1)
                gs = g[jy, jx]
                gc = gs - gs.mean(1, keepdim=True)
                zn = (fc * gc).sum(1) / (fn[:, 0] * (torch.sqrt((gc ** 2).sum(1)) + 1e-9))
                upd = zn > best
                best = torch.where(upd, zn, best)
                bu = torch.where(upd, u0 + sx, bu)
                bv = torch.where(upd, v0 + sy, bv)

        # ---------------- IC-GN ----------------
        fx = fx_img[iy, ix]
        fy = fy_img[iy, ix]
        J = torch.stack([fx, fx * dx, fx * dy, fy, fy * dx, fy * dy], -1)  # (P,N,6)
        Hs = torch.einsum("pni,pnj->pij", J, J)
        Hinv = torch.linalg.inv(Hs + 1e-6 * torch.eye(6, device=dev))
        # warp matrices
        Wm = torch.zeros(P, 3, 3, device=dev)
        Wm[:, 0, 0] = 1
        Wm[:, 1, 1] = 1
        Wm[:, 2, 2] = 1
        Wm[:, 0, 2] = bu
        Wm[:, 1, 2] = bv
        xi = torch.stack([dx, dy, torch.ones_like(dx)], 0)  # (3,N)
        active = torch.ones(P, dtype=torch.bool, device=dev)
        iters = torch.zeros(P, device=dev)
        for it in range(self.max_iter):
            loc = torch.einsum("pij,jn->pin", Wm[:, :2, :], xi)  # (P,2,N)
            gxs = px[:, None] + loc[:, 0]
            gys = py[:, None] + loc[:, 1]
            gs = bsample(gco, gxs, gys)
            gm = gs.mean(1, keepdim=True)
            gc = gs - gm
            gn = torch.sqrt((gc ** 2).sum(1, keepdim=True)) + 1e-9
            err = fc - fn / gn * gc                       # (P,N)
            b = torch.einsum("pni,pn->pi", J, err)
            dp = -torch.einsum("pij,pj->pi", Hinv, b)     # (P,6): du,dux,duy,dv,dvx,dvy
            Wd = torch.zeros(P, 3, 3, device=dev)
            Wd[:, 0, 0] = 1 + dp[:, 1]
            Wd[:, 0, 1] = dp[:, 2]
            Wd[:, 0, 2] = dp[:, 0]
            Wd[:, 1, 0] = dp[:, 4]
            Wd[:, 1, 1] = 1 + dp[:, 5]
            Wd[:, 1, 2] = dp[:, 3]
            Wd[:, 2, 2] = 1
            Wnew = Wm @ torch.linalg.inv(Wd)
            Wm = torch.where(active[:, None, None], Wnew, Wm)
            iters += active.float()
            nrm = torch.sqrt(dp[:, 0] ** 2 + dp[:, 3] ** 2 + (M * dp[:, 1]) ** 2 + (M * dp[:, 2]) ** 2
                             + (M * dp[:, 4]) ** 2 + (M * dp[:, 5]) ** 2)
            active &= nrm > self.tol
            if not bool(active.any()):
                break
        # final ZNCC
        loc = torch.einsum("pij,jn->pin", Wm[:, :2, :], xi)
        gs = bsample(gco, px[:, None] + loc[:, 0], py[:, None] + loc[:, 1])
        gc = gs - gs.mean(1, keepdim=True)
        zn = (fc * gc).sum(1) / (fn[:, 0] * (torch.sqrt((gc ** 2).sum(1)) + 1e-9))
        return Wm, zn, iters


def grid_to_dense(res: DICResult, H: int, W: int) -> np.ndarray:
    """Bilinear interpolation of the DIC grid to every pixel (NaN outside the grid hull)."""
    from scipy.interpolate import RegularGridInterpolator
    xs, ys = res.XS if hasattr(res, "XS") else res.xs[0], res.ys[:, 0]
    out = np.full((2, H, W), np.nan, np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    pts = np.stack([yy.ravel(), xx.ravel()], -1)
    for k, a in enumerate([res.u, res.v]):
        it = RegularGridInterpolator((ys, xs), a, bounds_error=False, fill_value=np.nan)
        out[k] = it(pts).reshape(H, W)
    return out
