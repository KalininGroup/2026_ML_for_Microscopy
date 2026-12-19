"""1.14 baseline: keep 10% / 25% of samples per curve, reconstruct by linear / cubic-spline interpolation. REAL data."""
import time, numpy as np
from scipy.interpolate import CubicSpline
from nsdata import load
t0 = time.time()
D = load("Forward"); F = D["force_nN"]; n = D["n"]; x = np.arange(n)
rng_ = np.ptp(F, axis=1)
bl = F[:, : n // 4]; noise = (bl - bl.mean(1, keepdims=True)).std(1)
print(f"curves {F.shape[0]} x {n} samples | median curve range {np.median(rng_):.2f} nN | median baseline std {np.median(noise):.3f} nN "
      f"= {100 * np.median(noise / rng_):.2f}% of range (noise floor)")
print("keep  pts  method  RMSE/range mean  median  p95   | |dFmax|/range med  |dAdhesion|/range med | bytes kept")
for frac in (0.10, 0.25):
    m = int(round(frac * n)); idx = np.unique(np.round(np.linspace(0, n - 1, m)).astype(int))
    for name in ("linear", "cubic"):
        if name == "linear":
            R = np.stack([np.interp(x, idx, f[idx]) for f in F])
        else:
            R = CubicSpline(idx, F[:, idx], axis=1)(x)
        e = np.sqrt(((R - F) ** 2).mean(1)) / rng_
        dmax = np.abs(R.max(1) - F.max(1)) / rng_; dadh = np.abs(R.min(1) - F.min(1)) / rng_
        print(f"{frac:.2f}  {len(idx):3d}  {name:6s}  {100 * e.mean():6.2f}%  {100 * np.median(e):6.2f}%  {100 * np.percentile(e, 95):6.2f}% |"
              f" {100 * np.median(dmax):6.2f}%  {100 * np.median(dadh):6.2f}% | {len(idx) * 2}/{n * 2} (int16)")
print(f"wall {time.time() - t0:.1f}s")
