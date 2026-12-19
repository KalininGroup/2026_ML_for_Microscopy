"""TDGL with a field factor per grain and thermal noise: does it describe the wall motion after the bias decreases?

Model: model_grain.py plus white noise of strength theta (solver/tdgl.c), one value for the whole image.
With theta = 0 a wall stops when the local field is below its pinning threshold; with theta > 0 it can creep.

Rules set before the scan:
  selection  only the grain area curves of HH frames 1-19 (pixel-weighted rms) choose sigma, ell, beta, m_right,
             m_bottom and theta; the whole image must keep 95% of its first frame
  tests      frames 20-38: grain areas; wall displacement in frames 22-31 (measured 7.9 nm/frame);
             rank correlation of the switching frame over disorder and noise seeds, against theta = 0 selected
             the same way; new area connected to old area (no domains away from the walls)
The boundaries separate the grains, so one scan over a single beta gives each grain at every m_g beta.

Run: python thermal.py          (scan, tests, saves data/processed/thermal.npz)
     python thermal.py --report (selection and frames 20-38 from the saved scan, no simulation)
"""
import itertools
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import binary_dilation, label

from creep import displacement
from load import PROCESSED
from model import DT, KEEP, T, WORKERS, Case, pixel_scores, switching_frame
from model_grain import FITTED, beta_map, disorder, grain_curves, grain_kept, measured
from tdgl_run import run

THETAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.45]
SIGMAS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
ELLS = [20, 40, 80]
BETAS = [0.0025, 0.004, 0.005, 0.006, 0.0075, 0.009, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.025, 0.03, 0.04, 0.055]
SEEDS = range(5)
OUT = PROCESSED / "thermal.npz"
if os.environ.get("SMOKE"):
    THETAS, SIGMAS, ELLS, BETAS, SEEDS = [0.0, 0.2], [0.4, 1.2], [40], [0.01, 0.025], range(2)
    OUT = PROCESSED / "thermal_smoke.npz"
FIRST, LATER = slice(1, 20), slice(20, None)


def dropped(c):
    """Frames 22-31 with the bias below its earlier maximum (as in creep.py)."""
    return np.array([i for i in range(22, 32) if c.bias[i] < c.bias[:i].max()])


def simulate(c, bmap, sigma, ell, theta, seed=0, noise_seed=0):
    a = disorder(c, sigma, ell, seed)
    p0 = np.where(c.favored[0], 1.0, -1.0)
    p0[c.gb] = 0.0
    dt = min(DT, 1.6 / (8 * c.kappa + 2 * a.max()))
    return run(p0, c.gb.astype(np.uint8), np.zeros(p0.shape), c.bias, int(round(T / dt)), dt, kappa=c.kappa, a=a,
               m=np.asarray(bmap, float), theta=theta, seed=1000 + noise_seed)


def motion(c, k, start, eligible):
    """Switched area (nm^2) and wall length (nm) of each grain in each frame (as in creep.py); they add up over grains."""
    n = len(c.bias)
    area, length = np.zeros((c.grain.max(), n)), np.zeros((c.grain.max(), n))
    for g in range(1, c.grain.max() + 1):
        with np.errstate(all="ignore"):
            d, w = displacement(k, start, eligible, c.px, n, c.grain == g)
        length[g - 1] = np.nan_to_num(w)
        area[g - 1] = [np.sum(eligible & (k == i) & (c.grain == g)) * c.px ** 2 if i else 0 for i in range(n)]
    return area, length


def joined(c, s, k):
    """Per grain: newly switched pixels, and those in patches that touch the favored area of the frame before."""
    n, eight = len(c.bias), np.ones((3, 3))
    out = np.zeros((c.grain.max(), 2))
    for i in range(1, n):
        new = (k == i) & c.valid
        comp, nc = label(new, eight)
        hit = np.zeros(nc + 1, bool)
        hit[np.unique(comp[binary_dilation(s[i - 1] & c.valid, eight) & new])] = True
        hit[0] = False
        for g in range(1, c.grain.max() + 1):
            q = new & (c.grain == g)
            out[g - 1] += q.sum(), (hit[comp] & q).sum()
    return out


def observe(c, s):
    n = len(c.bias)
    k = switching_frame(s, n)
    return (grain_curves(c, s), grain_kept(c, s), *motion(c, k, s[0] & c.valid, c.valid & ~s[0]), joined(c, s, k))


def scan(c):
    grid = list(itertools.product(THETAS, SIGMAS, ELLS, BETAS))
    print(f"scan: {len(grid)} runs")
    with ThreadPoolExecutor(WORKERS) as ex:
        out = list(ex.map(lambda q: observe(c, simulate(c, np.full(c.gb.shape, q[3]), q[1], q[2], q[0])), grid))
    shape = (len(THETAS), len(SIGMAS), len(ELLS), len(BETAS))
    return {name: np.array([o[j] for o in out]).reshape(*shape, *out[0][j].shape)
            for j, name in enumerate(("cur", "kept", "area", "length", "joined"))}


def select(c, z, t, frames=FIRST):
    """Best (sigma, ell, beta, m_g) at noise index t. Returns the b index of every grain."""
    meas, n = measured(c)
    err = np.mean((z["cur"][t][..., frames] - meas[:, frames]) ** 2, axis=-1) * n        # (S, L, B, G)
    kn = z["kept"][t] * n
    fit_idx = [c.grains[g] - 1 for g in FITTED]
    fixed = [g for g in range(len(n)) if g not in fit_idx]
    best = (np.inf, None)
    for cb in itertools.product(range(len(BETAS)), repeat=len(fit_idx)):
        e, k = err[..., fixed].sum(-1), kn[..., fixed].sum(-1)
        for g, j in zip(fit_idx, cb):
            e, k = e + err[:, :, j, g][..., None], k + kn[:, :, j, g][..., None]
        e = np.where(k / n.sum() < KEEP, np.inf, e)
        i = np.unravel_index(np.argmin(e), e.shape)
        if e[i] < best[0]:
            best = (e[i], i, cb)
    if not np.isfinite(best[0]):
        return None
    (s, l, b), cb = best[1], best[2]
    j = np.full(len(n), b)
    j[fit_idx] = cb
    return {"t": t, "s": s, "l": l, "j": j, "rms": np.sqrt(best[0] / n.sum())}


def measured_motion(c):
    n = len(c.bias)
    a, w = motion(c, np.where(c.cls == 1, c.k, n), c.favored[0] & c.valid, c.eligible)
    return a[:, 1:].sum(0) / w[:, 1:].sum(0)                                              # frames 1..n-1


def report(c, z, sels, dm):
    meas, n = measured(c)
    g, drop = np.arange(len(n)), dropped(c)
    for q in sels:
        if q is None:
            print("  no parameter set keeps 95% of the first frame")
            continue
        ix = (q["t"], q["s"], q["l"], q["j"], g)
        late = np.sqrt(np.sum(n * np.mean((z["cur"][ix][:, LATER] - meas[:, LATER]) ** 2, -1)) / n.sum())
        d = z["area"][ix][:, 1:].sum(0) / z["length"][ix][:, 1:].sum(0)
        jn = z["joined"][ix].sum(0)
        b = [BETAS[j] for j in q["j"]]
        mb = b[c.grains["central"] - 1]
        print(f"  theta {THETAS[q['t']]:<5}: sigma {SIGMAS[q['s']]}, ell {ELLS[q['l']]}, beta {mb}, "
              + ", ".join(f"m_{x} {b[c.grains[x] - 1] / mb:.2f}" for x in FITTED)
              + f" | rms 1-19 {q['rms']:.4f}, 20-38 {late:.4f} | wall 22-31: {d[drop - 1].mean():.1f} (min {d[drop - 1].min():.1f}), "
              f"peak 1-21 {d[:21].max():.0f}, rms of d 20-38 {np.sqrt(np.mean((d[19:] - dm[19:]) ** 2)):.1f} nm | joined {jn[1] / jn[0]:.3f}"
              " | last frame " + ", ".join(f"{x} {z['cur'][ix][i - 1, -1]:.2f}/{meas[i - 1, -1]:.2f}" for x, i in c.grains.items()))


def check_seeds(c, q, dm):
    """Combined runs over disorder seeds and noise seeds."""
    bm = beta_map(c, {g + 1: BETAS[j] for g, j in enumerate(q["j"])})
    th, drop = THETAS[q["t"]], dropped(c)
    jobs = [(s, r) for s in SEEDS for r in (range(2) if th > 0 else range(1))]

    def one(sr):
        s = simulate(c, bm, SIGMAS[q["s"]], ELLS[q["l"]], th, *sr)
        k = switching_frame(s, len(c.bias))
        a, w = motion(c, k, s[0] & c.valid, c.valid & ~s[0])
        return (*pixel_scores(c, k), a[:, 1:].sum(0) / w[:, 1:].sum(0), grain_curves(c, s), s if sr == (0, 0) else None)

    with ThreadPoolExecutor(min(WORKERS, len(jobs))) as ex:
        out = list(ex.map(one, jobs))
    rho, bal, d = np.array([o[1] for o in out]), np.array([o[0] for o in out]), np.array([o[2] for o in out])
    low = d[:, drop - 1].mean(1)
    print(f"  theta {th:<5}: {len(jobs)} runs; rank corr. {rho.mean():+.3f} ({rho.min():+.3f} to {rho.max():+.3f}), "
          f"balanced accuracy {bal.mean():.3f}, wall 22-31 {low.mean():.1f} ({low.min():.1f} to {low.max():.1f}; measured {dm[drop - 1].mean():.1f}), "
          f"peak 1-21 {d[:, :21].max(1).mean():.0f} (measured {dm[:21].max():.0f})")
    return dict(rho=rho, bal=bal, d=d, curves=np.array([o[3] for o in out]), sign=out[0][4], jobs=np.array(jobs))


def main(simulate_=True):
    c = Case("HH")
    dm = measured_motion(c)
    drop = dropped(c)
    print(f"measured wall displacement, frames {drop}: {dm[drop - 1].mean():.2f} nm/frame")
    if simulate_:
        z = scan(c)
        np.savez_compressed(OUT, **z)
    else:
        z = np.load(OUT)
        z = {k: z[k] for k in ("cur", "kept", "area", "length", "joined")}
    sels = [select(c, z, t) for t in range(len(THETAS))]
    print("\nBest set at each theta, chosen on frames 1-19")
    report(c, z, sels, dm)
    print("\nFor comparison, chosen on all frames")
    report(c, z, [select(c, z, t, slice(1, None)) for t in range(len(THETAS))], dm)
    ok = [q for q in sels if q is not None]
    best = min(ok, key=lambda q: q["rms"])
    print(f"\nChosen on frames 1-19: theta {THETAS[best['t']]}")
    if simulate_:
        print("\nSeeds")
        res = {f"t{q['t']}_{k}": v for q in ok for k, v in check_seeds(c, q, dm).items()}
        np.savez_compressed(OUT, **z, **res, measured_d=dm, best=best["t"], thetas=THETAS)


if __name__ == "__main__":
    main("--report" not in sys.argv)
