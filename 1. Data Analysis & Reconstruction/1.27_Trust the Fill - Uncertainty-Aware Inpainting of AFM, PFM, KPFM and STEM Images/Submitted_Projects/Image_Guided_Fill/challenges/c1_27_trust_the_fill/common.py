"""Data, practice holes, metrics and the two classical fills (biharmonic, Gaussian process) for challenge 1.27."""
import json, os
import numpy as np, torch
from scipy.stats import norm
from skimage.metrics import structural_similarity
from skimage.restoration import inpaint_biharmonic

ROOT = os.environ.get("ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")))
MASKED = f"{ROOT}/data/1.27/masked"
OUT = f"{ROOT}/outputs/1.27"
SETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
KINDS = ["scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff"]
DEV = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT, exist_ok=True)


def load():
    """List of dicts: id, dataset, kind, x (NaN = missing), miss (True = missing)."""
    out = []
    for d in SETS:
        z = np.load(f"{MASKED}/{d}.npz")
        for e in json.load(open(f"{MASKED}/{d}_manifest.json")):
            out.append(dict(id=e["id"], dataset=d, kind=e["mask_kind"], x=z[e["id"] + "__masked"].astype(np.float64),
                            miss=z[e["id"] + "__mask"].astype(bool)))
    return out


def practice(images, rng, hosts, per_kind=1):
    """Practice holes with known truth: the mask of ANOTHER image of the set (randomly flipped) is laid on a host image.
    Only pixels that we were given are scored. Yields (host, kind, all missing pixels, scored pixels)."""
    for h in hosts:
        for k in KINDS:
            donors = [i for i in images if i["kind"] == k and i["id"] != h["id"]]
            for _ in range(per_kind):
                m = donors[rng.integers(len(donors))]["miss"]
                if rng.random() < .5: m = m[:, ::-1]
                if k != "cutoff" and rng.random() < .5: m = m[::-1]
                miss = h["miss"] | m
                yield h, k, miss, m & ~h["miss"]


def crps(e, s):
    z = e / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def metrics(truth, mean, std, score):
    """The organisers' metrics as their guide describes them, on the scored pixels; truth may hold NaN elsewhere."""
    r = np.nanmax(truth) - np.nanmin(truth)
    e = np.abs(truth - mean)[score] / r
    s = np.maximum(std[score] / r, 1e-9)
    full = np.where(np.isnan(truth), mean, truth)
    sm = structural_similarity(full, np.where(score, mean, full), data_range=r, full=True)[1]
    cov = {q: np.mean(e <= norm.ppf(.5 + q / 2) * s) for q in (.5, .8, .9, .95)}
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.
    return dict(nrmse=float(np.sqrt(np.mean(e ** 2))), ssim=float(sm[score].mean()), pearson=cc(truth[score], mean[score]),
                crps=float(crps(e, s).mean()), calib=float(np.mean([abs(c - q) for q, c in cov.items()])),
                cov90=float(cov[.9]), ue=cc(e, s))


def biharmonic(x, miss):
    lo, sc = np.mean(x[~miss]), np.std(x[~miss])
    return inpaint_biharmonic(np.where(miss, 0, (x - lo) / sc), miss, split_into_regions=False) * sc + lo


def total_variation(x, miss, steps=1500):
    """The fill with the smallest total variation that leaves the known pixels untouched (Chambolle-Pock, started from biharmonic)."""
    lo, sc = np.mean(x[~miss]), np.std(x[~miss])
    f = np.where(miss, 0, (x - lo) / sc); u = (biharmonic(x, miss) - lo) / sc; v = u.copy(); t = .35
    u = np.where(miss, np.clip(u, f.min(), f.max()), f); py, px = np.zeros_like(u), np.zeros_like(u)
    for _ in range(steps):
        py[:-1] += t * np.diff(v, axis=0); px[:, :-1] += t * np.diff(v, axis=1)
        n = np.maximum(1, np.hypot(py, px)); py /= n; px /= n
        div = py + px; div[1:] -= py[:-1]; div[:, 1:] -= px[:, :-1]
        w = np.where(miss, u + t * div, f); v = 2 * w - u; u = w
    return u * sc + lo


# ---------------------------------------------------------------- Gaussian process (kriging)
def covariance(z, known, flat, reach):
    """Covariance of the image against the shift (dy, dx), measured on the known pixels: no formula is assumed, so grain size,
    scan-line streaks and crystal periods are all in it. Long shifts are faded out and the spectrum is made non-negative."""
    n = 512
    f = np.fft.rfft2(np.where(known, z, 0), (n, n)); g = np.fft.rfft2(known.astype(float), (n, n))
    num = np.fft.irfft2(np.abs(f) ** 2, (n, n)); cnt = np.fft.irfft2(np.abs(g) ** 2, (n, n))
    c = num / np.maximum(cnt, 1)
    d = np.minimum(np.arange(n), n - np.arange(n)); r = np.hypot(d[:, None], d[None])
    w = np.clip((reach - r) / (reach - flat), 0, 1); w = w * w * (3 - 2 * w)
    c = np.where(cnt > 200, c, 0) * w
    s = np.maximum(np.fft.fft2(c).real, 0)
    return np.fft.ifft2(s).real


def covariance_filled(x, miss):
    """The same, for smooth images: measured on the biharmonic fill, with large holes and the border faded out. The estimate on
    known pixels alone contains a little false noise, which spoils narrow gaps of a smooth surface."""
    from scipy.ndimage import distance_transform_edt as edt
    b = biharmonic(x, miss); b = (b - x[~miss].mean()) / x[~miss].std()
    ok = np.pad(edt(miss) <= 4, 1)
    w = np.clip(edt(ok)[1:-1, 1:-1] / 32, 0, 1); w = w * w * (3 - 2 * w)
    b = b - (b * w).sum() / w.sum()
    return np.fft.ifft2(np.abs(np.fft.fft2(b * w, (512, 512))) ** 2).real / (w ** 2).sum()


def gp_auto(x, miss, **kw):
    """Hide the known pixels under the image's own hole pattern (flipped), fill them with both covariances, keep the better one."""
    own = miss[::-1] | miss[:, ::-1] if miss.mean() < .12 else np.roll(miss, 1, 0) if miss.any(1).mean() > .99 else miss[::-1]
    test = own & ~miss; i = np.argwhere(test); keep = np.zeros_like(miss)
    i = i[np.random.default_rng(0).permutation(len(i))[:600]]; keep[i[:, 0], i[:, 1]] = True
    c = [crps(np.abs(x - m)[keep], s[keep]).mean() for m, s in (gp(x, miss | test, targets=keep, filled=f, **kw) for f in (False, True))]
    return gp(x, miss, filled=bool(c[1] < c[0]), **kw) + (bool(c[1] < c[0]),)


@torch.no_grad()
def gp(x, miss, near=100, far=50, flat=20, reach=90, nugget=1e-5, cell=4, batch=64, targets=None, filled=False):
    """Mean and std at the missing pixels (ordinary kriging: the local mean is unknown). The missing pixels of one small
    cell x cell square share one linear system: the `near` closest known pixels and `far` from a thin random set further away."""
    from scipy.spatial import cKDTree
    known = ~miss
    m0, s0 = x[known].mean(), x[known].std()
    z = np.where(known, (x - m0) / s0, 0)
    C = torch.tensor(covariance_filled(x, miss) if filled else covariance(z, known, flat, reach), device=DEV)
    kp = np.argwhere(known); thin = np.random.default_rng(0).permutation(len(kp))[:len(kp) // 25]
    t1, t2 = cKDTree(kp), cKDTree(kp[thin]); zt = torch.tensor(z, device=DEV)
    tg = np.argwhere(miss if targets is None else targets)
    key = tg[:, 0] // cell * 1000 + tg[:, 1] // cell; o = np.argsort(key, kind="stable"); tg = tg[o]
    groups = np.split(tg, np.flatnonzero(np.diff(key[o])) + 1)
    mean, std = np.where(known, x, 0.), np.zeros_like(x)
    look = lambda d: C[d[..., 0] % 512, d[..., 1] % 512]
    for b in range(0, len(groups), batch):
        g = groups[b:b + batch]; c = np.stack([q.mean(0) for q in g])
        t = np.stack([np.resize(q, (cell * cell, 2)) for q in g])                     # padded by repetition
        n1 = t1.query(c, near)[1]; n2 = thin[t2.query(c, far)[1]]
        twin = np.concatenate([np.zeros_like(n1, bool), (n2[:, :, None] == n1[:, None]).any(2)], 1)   # in both lists
        p, q = torch.tensor(kp[np.concatenate([n1, n2], 1)], device=DEV), torch.tensor(t, device=DEV)
        K = look(p[:, :, None] - p[:, None]) + torch.diag_embed(nugget + 1e6 * torch.tensor(twin, device=DEV, dtype=C.dtype))
        k = look(p[:, :, None] - q[:, None]); y = zt[p[..., 0], p[..., 1]]; one = torch.ones_like(y)[..., None]
        L, info = torch.linalg.cholesky_ex(K)
        if info.any(): L = torch.linalg.cholesky(K + 1e-3 * torch.eye(K.shape[1], device=DEV, dtype=K.dtype))
        S = torch.cholesky_solve(torch.cat([k, one], -1), L); w, u = S[..., :-1], S[..., -1:]
        gap = 1 - w.sum(1, keepdim=True); us = u.sum(1, keepdim=True)
        mu = ((w + gap / us * u) * y[..., None]).sum(1)
        var = C[0, 0] + nugget - (w * k).sum(1) + (gap ** 2 / us)[:, 0]
        mean[t[..., 0], t[..., 1]] = mu.cpu().numpy() * s0 + m0
        std[t[..., 0], t[..., 1]] = np.sqrt(np.maximum(var.cpu().numpy(), 1e-8)) * s0
    return mean, std
