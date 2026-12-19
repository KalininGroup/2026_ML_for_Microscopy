# exp50: the joint specimen + aberration fit on real Themis data (Weizmann 4D-STEM, 200 kV, one defocus near 66 nm).
# The twin polish fits a defocus series; this scan has one defocus, so the fit uses a block of neighbouring scan
# positions instead (each a Ronchigram of a shifted probe on the same film: the ptychography form of the same idea).
# No ground truth exists. The test is consistency: start from parallax (exp37, full scan), fit 5 separate blocks, and
# compare the blocks with each other and with parallax. A wrong scan convention shows as a higher loss, so both
# probe-shift signs are run and the lower loss kept.
# usage: exp50_wz_joint.py [steps]
import sys; sys.path.insert(0, "align")
import numpy as np, torch, torch.nn.functional as Fn
import measure as M

LAM = 0.025079
K = 75e-6 / 0.115                      # rad per unbinned detector pixel (exp37)
BIN, STEP = 4, 7.06                    # detector binning of the cached stack; scan step (A)
CEN, RAD = (119.6, 120.5), 97.6        # disc center and radius, unbinned px (exp37)
ROT = np.radians(267.08)               # scan -> detector rotation, mirror False (exp37)
N, DX, UP, NB = 1024, 0.2, 4, 6        # grid, A per px (FOV 205 A), film coarsening, block side (positions)
dev = torch.device("cuda")
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 400

import os
# TAG "_zlp": the independent energy-filtered recording of the same area, with its own parallax start
TAG = os.environ.get("TAG", "")
B = np.load(f"align/results/exp37_bin4{TAG}.npy", mmap_mode="r")
c_par = np.load(f"align/results/exp37_coeffs_mirror0{TAG}.npy")[0]   # parallax, full scan

f = np.fft.fftfreq(N, DX)
kx, ky = np.meshgrid(f, f)
T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
tx, ty = T(kx * LAM, torch.float64), T(ky * LAM, torch.float64)
AP = RAD * K
A = T(np.clip((AP / LAM - np.hypot(kx, ky)) * N * DX + 0.5, 0, 1))
# detector: binned pixels inside 0.95 of the disc, sampled from the fftshifted intensity after a box average of
# one binned pixel's width (2.6 mrad = ~21 grid px)
yy, xx = np.indices(B.shape[2:])
px, py = (xx + 0.5) * BIN - 0.5, (yy + 0.5) * BIN - 0.5
sel = np.hypot(px - CEN[0], py - CEN[1]) < 0.95 * RAD
thx, thy = (px[sel] - CEN[0]) * K, (py[sel] - CEN[1]) * K
gx, gy = thx / LAM * N * DX + N / 2, thy / LAM * N * DX + N / 2
x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int); ax, ay = gx - x0, gy - y0
IDX = [T(y * N + x, torch.int64) for x, y in ((x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1))]
WTS = [T((1 - ax) * (1 - ay)), T(ax * (1 - ay)), T((1 - ax) * ay), T(ax * ay)]
KW = int(round(BIN * K / LAM * N * DX)) | 1


def chi(c):
    t2 = tx**2 + ty**2; th = torch.sqrt(t2); ph = torch.atan2(ty, tx)
    v = (0.5 * t2 * (c[0] + c[1] * torch.cos(2 * ph) + c[2] * torch.sin(2 * ph))
         + th * t2 / 3 * (c[5] * torch.cos(3 * ph) + c[6] * torch.sin(3 * ph) + 3 * (c[3] * torch.cos(ph) + c[4] * torch.sin(ph)))
         + 0.25 * t2**2 * (c[7] + c[8] * torch.cos(4 * ph) + c[9] * torch.sin(4 * ph)))
    return 2 * np.pi / LAM * v


def block(r0, c0, sgn):
    Q = np.array([[np.cos(ROT), -np.sin(ROT)], [np.sin(ROT), np.cos(ROT)]])
    pos = [sgn * Q @ (np.array([j - (NB - 1) / 2, i - (NB - 1) / 2]) * STEP) for i in range(NB) for j in range(NB)]
    ramps = [torch.polar(torch.ones_like(tx), -2 * np.pi * (tx * p[0] + ty * p[1]) / LAM).to(torch.complex64) for p in pos]
    ys = [T(np.asarray(B[r0 + i, c0 + j])[sel]) for i in range(NB) for j in range(NB)]
    TU = torch.tensor([7, 7, 7, 116, 116, 348, 348, 15500, 15500, 15500], dtype=torch.float64, device=dev)
    c0t = T(c_par, torch.float64)
    u = torch.zeros(10, dtype=torch.float64, device=dev, requires_grad=True)
    lo = torch.zeros((1, 1, N // UP, N // UP), device=dev, requires_grad=True)
    lg = torch.zeros((), device=dev, requires_grad=True)
    scale = float(np.mean([y.mean().item() for y in ys]))
    opt_c = torch.optim.Adam([u], lr=0.05); opt_o = torch.optim.Adam([lo, lg], lr=0.02)
    for it in range(steps):
        opt_c.zero_grad(); opt_o.zero_grad(); c = c0t + u * TU
        obj = torch.polar(torch.ones((N, N), device=dev), Fn.interpolate(lo, scale_factor=UP, mode="bilinear", align_corners=False)[0, 0])
        ch = chi(c); P = A * torch.polar(torch.ones_like(ch), -ch).to(torch.complex64)
        loss = 0
        for ramp, y in zip(ramps, ys):
            I = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifft2(P * ramp) * obj).abs().square())
            I = Fn.avg_pool2d(I[None, None], KW, 1, KW // 2)[0, 0].reshape(-1)
            I = sum(w * I[i] for i, w in zip(IDX, WTS))
            I = I / I.mean().detach() * scale * torch.exp(lg)
            loss = loss + ((I + 1e-6).sqrt() - y.clamp_min(0).sqrt()).square().mean()
        loss.backward()
        if it >= 30: opt_c.step()
        opt_o.step()
    return (c0t + u * TU).detach().cpu().numpy(), loss.item() / len(ys)


def fmt(c):
    ab = M.to_ab(c)
    return "C1 {C1:6.2f} nm  A1 {A1:5.2f} nm  B2 {B2:5.1f} nm  A2 {A2:5.1f} nm  C3 {C3:6.2f} um".format(**ab)


if __name__ == "__main__":
    print(f"parallax start: {fmt(c_par)}", flush=True)
    for r0, c0 in ((47, 47), (47, 147), (147, 47), (147, 147), (97, 97)):
        res = {s: block(r0, c0, s) for s in (1, -1)}
        s = min(res, key=lambda k: res[k][1])
        print(f"block {r0},{c0}: loss +1 {res[1][1]:.4f} -1 {res[-1][1]:.4f}  kept {s:+d}: {fmt(res[s][0])}", flush=True)
