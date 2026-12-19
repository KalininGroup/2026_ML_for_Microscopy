"""Benchmark the training-free Fourier Focus estimator on SEM-FASTGym volumes (grid simulator).

usage:
  python bench.py DATA_ROOT [--vols vol_01 ...] [--out results.json] [--workers 8]
                  [--normalize] [--starts all|corners|N]

DATA_ROOT has vol_XX/ folders, each with dataset_labels.csv and img_Z*_X*_Y*.png.
Episode = start at a grid point (iz, ix, iy); every distinct grid image the policy looks
at costs 1 image (the start image included). Exact hit = final point is the label (0,0,0).

Outputs: per-volume and overall exact-hit %, mean images, focus/stig hit %, plus
diagnostics (per-volume k, z0 error from one triplet, astig matrix M).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dfd  # noqa: E402

SHAPE = (388, 388)


def imread(path):
    try:
        from PIL import Image
        a = np.asarray(Image.open(path), dtype=np.float64)
    except ImportError:
        from skimage import io
        a = io.imread(path).astype(np.float64)
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    return a


# ------------------------------------------------------------------ volume
class Volume:
    def __init__(self, vdir: Path, cache_dir: Path | None = None, normalize=False):
        self.name = vdir.name
        rows = list(csv.DictReader(open(vdir / "dataset_labels.csv")))
        dZ = np.array([float(r["dZ"]) for r in rows])
        dX = np.array([float(r["dSx"]) for r in rows])
        dY = np.array([float(r["dSy"]) for r in rows])
        self.zv, self.xv, self.yv = np.unique(dZ), np.unique(dX), np.unique(dY)
        self.shape = (len(self.zv), len(self.xv), len(self.yv))
        self.opt = (int(np.argmin(abs(self.zv))), int(np.argmin(abs(self.xv))), int(np.argmin(abs(self.yv))))
        self.files = {}
        for r, z, x, y in zip(rows, dZ, dX, dY):
            key = (int(np.searchsorted(self.zv, z)), int(np.searchsorted(self.xv, x)), int(np.searchsorted(self.yv, y)))
            self.files[key] = vdir / r["filename"]
        self.zstep = float(np.median(np.diff(self.zv)))
        self.xstep = float(np.median(np.diff(self.xv))) if len(self.xv) > 1 else 1.0
        self.ystep = float(np.median(np.diff(self.yv))) if len(self.yv) > 1 else 1.0
        self.bins = dfd.PolarBins(SHAPE)
        self.normalize = normalize
        self._spec = {}
        tag = "_norm" if normalize else ""
        self.cache = (cache_dir / f"{self.name}{tag}_spec.npz") if cache_dir else None
        if self.cache and self.cache.exists():
            d = np.load(self.cache)
            for kk, P, N in zip(d["keys"], d["P"], d["N"]):
                self._spec[tuple(int(v) for v in kk)] = (P.astype(float), N.astype(float))

    def spec(self, key):
        if key not in self._spec:
            img = imread(self.files[key])
            if img.shape != SHAPE:
                raise ValueError(f"{self.files[key]} shape {img.shape}")
            if self.normalize:  # divide brightness out
                img = img / max(img.mean(), 1e-6) * 100.0
            self._spec[key] = self.bins.spectrum(img)
        return self._spec[key]

    def precompute(self):
        for key in self.files:
            self.spec(key)
        if self.cache:
            keys = np.array(list(self._spec.keys()))
            P = np.array([self._spec[tuple(k)][0] for k in keys], np.float32)
            N = np.array([self._spec[tuple(k)][1] for k in keys], np.float32)
            np.savez(self.cache, keys=keys, P=P, N=N)


# ------------------------------------------------------------------ policy
class Episode:
    def __init__(self, vol: Volume):
        self.vol = vol
        self.seen = set()

    def look(self, key):
        key = tuple(int(v) for v in key)
        self.seen.add(key)
        return self.vol.spec(key)


def clipk(vol, key):
    return tuple(int(np.clip(v, 0, n - 1)) for v, n in zip(key, vol.shape))


def triplet(vol, z, h):
    """Three focus indices centred on z with half-spacing h, kept inside the grid."""
    n = vol.shape[0]
    h = max(1, min(h, (n - 1) // 2))
    zc = int(np.clip(z, h, n - 1 - h))
    return [zc - h, zc, zc + h]


def dfd_policy(vol: Volume, start, M_inv=None, h0=2, rounds=4, polish=True, k2_prior=None):
    """Probe-triplet -> jump -> repeat; optional +-1 stig polish by spectral blur comparison.

    Units inside: focus in grid steps, stig in grid steps of that volume. M_inv maps the
    astigmatism vector alpha (focus steps) to the stig correction (stig steps). If None,
    stig is solved by the polish step only.
    """
    ep = Episode(vol)
    z, x, y = start
    ep.look((z, x, y))
    h = h0
    hist = []
    for r in range(rounds):
        zs = triplet(vol, z, h)
        specs = [ep.look((zz, x, y)) for zz in zs]
        e = dfd.estimate_focus(zs, specs, vol.bins, k2_prior=k2_prior)
        hist.append((zs, x, y, e.z0, e.alpha.tolist() if e.ok else None))
        if not e.ok or not np.isfinite(e.z0):
            # unreliable: step toward the sharpest of the triplet
            znew = zs[int(np.argmax([np.sum(np.clip(P - N, 0, None) * vol.bins.fr**2) for P, N in specs]))]
            xn, yn = x, y
        else:
            znew = int(np.clip(round(e.z0), 0, vol.shape[0] - 1))
            xn, yn = x, y
            if M_inv is not None and np.all(np.isfinite(e.alpha)):
                ds = M_inv @ e.alpha
                xn, yn = clipk(vol, (0, round(x - ds[0]), round(y - ds[1])))[1:]
        moved = (znew, xn, yn) != (z, x, y)
        z, x, y = znew, xn, yn
        h = 1
        if not moved and r > 0:
            break
    ep.look((z, x, y))
    if polish:
        z, x, y = polish_search(ep, (z, x, y))
    return (z, x, y), len(ep.seen), hist


def blur_rank(ep, keys):
    """Index of the sharpest frame by spectral iso blur differences vs keys[0] (brightness-free)."""
    ref = ep.look(keys[0])
    best, bi = 0.0, 0
    for i, kk in enumerate(keys[1:], 1):
        dc = dfd.delta_cov(ep.vol.bins, ref, ep.look(kk))
        if dc is not None and dc.iso < best:
            best, bi = dc.iso, i
    return bi


def polish_search(ep, cur, max_iter=4, axes=(1, 2, 0)):
    """Coordinate descent on spectral blur: compare +-1 along each axis, move if sharper."""
    vol = ep.vol
    for _ in range(max_iter):
        moved = False
        for ax in axes:
            cand = [cur]
            for s in (-1, 1):
                k = list(cur)
                k[ax] += s
                if 0 <= k[ax] < vol.shape[ax]:
                    cand.append(tuple(k))
            bi = blur_rank(ep, cand)
            if bi:
                cur, moved = cand[bi], True
        if not moved:
            break
    return cur


# ------------------------------------------------------------------ diagnostics
def diagnose(vol: Volume):
    """Per volume: k (px/step), z0 bias, alpha vs stig offset regression (M, focus-steps/stig-step)."""
    zc = vol.opt[0]
    out = {"vol": vol.name, "shape": vol.shape, "zstep": vol.zstep, "xstep": vol.xstep, "ystep": vol.ystep}
    A, Y, z0e, k2s = [], [], [], []
    for x in range(vol.shape[1]):
        for y in range(vol.shape[2]):
            zs = triplet(vol, zc, 2)
            ep = Episode(vol)
            e = dfd.estimate_focus(zs, [ep.look((zz, x, y)) for zz in zs], vol.bins)
            if e.ok:
                A.append([x - vol.opt[1], y - vol.opt[2]])
                Y.append(e.alpha)
                z0e.append(e.z0 - zc)
                k2s.append(e.k2)
    A, Y = np.array(A, float), np.array(Y)
    out["k_px_per_step_median"] = float(np.sqrt(np.nanmedian(k2s)))
    zc_only = [z for a, z in zip(A, z0e) if not a.any()]
    out["z0_err_steps_at_opt_stig"] = float(zc_only[0]) if zc_only else None
    out["z0_err_steps_all_stig"] = dict(median=float(np.median(z0e)), mad=float(np.median(np.abs(z0e - np.median(z0e)))))
    X = np.column_stack([A, np.ones(len(A))])
    C, *_ = np.linalg.lstsq(X, Y, rcond=None)  # Y = X C ; alpha = M a + b
    M = C[:2].T
    pred = X @ C
    out["M_steps"] = M.tolist()
    out["alpha_offset"] = C[2].tolist()
    out["alpha_R2"] = float(1 - np.sum((Y - pred) ** 2) / np.sum((Y - Y.mean(0)) ** 2))
    # DAC units: alpha_DAC = M_dac @ dS_DAC
    out["M_dac"] = (M * vol.zstep / np.array([vol.xstep, vol.ystep])[None, :]).tolist()
    return out


def run_volume(args):
    vdir, cache, normalize, starts, M_inv_dac, polish = args
    vol = Volume(Path(vdir), Path(cache) if cache else None, normalize)
    t0 = time.time()
    vol.precompute()
    diag = diagnose(vol)
    keys = sorted(vol.files)
    if starts == "corners":
        keys = [k for k in keys if all(v in (0, n - 1) or v == o for v, n, o in zip(k, vol.shape, vol.opt))]
    elif starts != "all":
        rng = np.random.default_rng(0)
        keys = [keys[i] for i in rng.choice(len(keys), min(int(starts), len(keys)), replace=False)]
    res = {}
    for mode, Md in (("focus+polish", None), ("Mjump+polish", M_inv_dac)):
        if mode == "Mjump+polish" and Md is None:
            continue
        Mi = None
        if Md is not None:  # DAC -> steps for this volume: ds_steps = Mi @ alpha_steps
            Mi = np.diag([1 / vol.xstep, 1 / vol.ystep]) @ np.array(Md) * vol.zstep
        hits = fz = st = 0
        imgs = []
        for s in keys:
            fin, n, _ = dfd_policy(vol, s, M_inv=Mi, polish=polish)
            hits += fin == vol.opt
            fz += fin[0] == vol.opt[0]
            st += fin[1:] == vol.opt[1:]
            imgs.append(n)
        res[mode] = dict(n=len(keys), exact=hits / len(keys), focus_hit=fz / len(keys),
                         stig_hit=st / len(keys), images_mean=float(np.mean(imgs)),
                         images_p90=float(np.percentile(imgs, 90)))
    return dict(vol=vol.name, diag=diag, res=res, secs=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--vols", nargs="*")
    ap.add_argument("--out", default="dfd_results.json")
    ap.add_argument("--cache", default="spec_cache")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--starts", default="all")
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--M-inv-dac", default=None, help="json 2x2 matrix (stig DAC per focus DAC of alpha)")
    a = ap.parse_args()
    root = Path(a.root)
    vols = a.vols or sorted(p.name for p in root.glob("vol_*") if p.is_dir())
    Path(a.cache).mkdir(exist_ok=True)
    Md = json.loads(a.M_inv_dac) if a.M_inv_dac else None
    jobs = [(str(root / v), a.cache, a.normalize, a.starts, Md, not a.no_polish) for v in vols]
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_volume, jobs):
            out.append(r)
            line = "  ".join(f"{m}: exact {v['exact']*100:5.1f}% focus {v['focus_hit']*100:5.1f}% "
                             f"stig {v['stig_hit']*100:5.1f}% imgs {v['images_mean']:.1f}" for m, v in r["res"].items())
            d = r["diag"]
            print(f"{r['vol']} {d['shape']} k={d['k_px_per_step_median']:.2f}px/step "
                  f"z0err@opt={d['z0_err_steps_at_opt_stig']} R2a={d['alpha_R2']:.2f} | {line}", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for m in ("focus+polish", "Mjump+polish"):
        rr = [r["res"][m] for r in out if m in r["res"]]
        if rr:
            n = sum(x["n"] for x in rr)
            print(f"OVERALL {m}: exact {sum(x['exact']*x['n'] for x in rr)/n*100:.1f}%  "
                  f"images {sum(x['images_mean']*x['n'] for x in rr)/n:.2f}  (episode-weighted)  "
                  f"vol-mean exact {np.mean([x['exact'] for x in rr])*100:.1f}%")


if __name__ == "__main__":
    main()
