#!/usr/bin/env python
"""fit_mystery_A.py: for Challenge 1, track A (mystery-A).

    python fit_mystery_A.py --selftest          # synthetic mystery with a known answer, scored
    python fit_mystery_A.py                     # real mystery-A data -> mystery-A.profile.json

It wraps your four models behind one code path:
    focal    : radial power spectra of the 5-image TEM series + 1D CNN  -> CsUnc, Cc, dE, convTEM
    diff     : polar diffraction pattern + 2D CNN                       -> camLCal, ellip, ellipAng
    haadf    : lattice-cropped HAADF image, two feature views of the same simulations
        H1   : spot-free second moments + flow                          -> scanAspect, scanShear
        H2   : polar FFT of the crop + 2D CNN                           -> magCal, sourceSize
Every simulation is cached to disk (cache/), so a rerun or a larger --n-* only simulates what is missing.
The point estimate for each parameter maximizes the expected score 100*exp(-|err|/tol) under the posterior.
"""
import argparse
import pickle
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from skimage.feature import peak_local_max

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
os.environ.setdefault("TEMVIEW_ROOT", str(REPO.parent / "TEM-view"))
sys.path.insert(0, str(REPO / "kit"))
CH1 = REPO / "challenges" / "01-twin-vs-reality"
DATA = CH1 / "data" / "mystery-A"
sys.path.insert(0, str(CH1))

RNG = np.random.default_rng(0)          # shot noise for simulated data
DEFOCI = [-150.0, -120.0, -90.0, -60.0, -30.0]
MEAN_COUNTS = 200.0                     # README: about 200 electrons per pixel

# ---------------------------------------------------------------------------------------------------------------
# simulator access
# ---------------------------------------------------------------------------------------------------------------
_TEM, _BASE = None, None


def tem():
    global _TEM, _BASE
    if _TEM is None:
        import temview_kit as tk
        _TEM = tk.connect()
        _BASE = _TEM.profile()
    return _TEM


def base():
    tem()
    return _BASE


def use_profile(fields):
    t = tem()
    t.set_profile({**_BASE, **{k: float(v) for k, v in fields.items()}})
    return t


def finish(img):
    """Match the mystery data: rescale to a mean of 200 counts/pixel, then Poisson noise."""
    a = np.clip(np.asarray(img, dtype=np.float64), 0, None)
    a *= MEAN_COUNTS / max(a.mean(), 1e-12)
    return RNG.poisson(a).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# raw-data simulators (the only slow part) and real-data loaders
# ---------------------------------------------------------------------------------------------------------------
def sim_focal(fields):
    t = use_profile(fields)
    t.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
    out = []
    for df in DEFOCI:
        t.set(defocus_nm=df)
        out.append(finish(t.acquire()["image"]))
    return np.stack(out)


def sim_diff(fields):
    t = use_profile(fields)
    t.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000)
    return finish(t.acquire()["pattern"])


def sim_haadf(fields):
    t = use_profile(fields)
    t.set(mode="stem", specimen="sto", kV=200, corrector=True, detector="haadf", convergence_mrad=22, fov_nm=5)
    return finish(t.acquire().image)


def real_focal():
    return np.load(DATA / "tem_focal_series.npz")["images"].astype(np.float32)


def real_diff():
    return np.load(DATA / "diffraction_au.npz")["pattern"].astype(np.float32)


def real_haadf():
    return np.load(DATA / "stem_haadf_sto.npz")["image"].astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# featurizers: raw data -> flat float32 vector (identical for simulated and real data)
# ---------------------------------------------------------------------------------------------------------------
def radial_ps(img, nbins=90):
    a = img - img.mean()
    f = np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))))) ** 2
    y, x = np.indices(f.shape)
    r = np.hypot(y - f.shape[0] // 2, x - f.shape[1] // 2).astype(int)
    p = np.bincount(r.ravel(), f.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    return np.log(p[3:nbins])


def feat_focal(series):                                   # (5, 87)
    return np.stack([radial_ps(i) for i in series]).astype(np.float32).ravel()


def feat_diff(arr):                                       # (1, 180, 128)
    arr = np.log1p(np.asarray(arr, dtype=np.float32))
    polar = cv2.warpPolar(arr, (160, 180), (127.5, 127.5), 127, cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR)
    polar = polar[:, 32:]
    polar = polar - np.median(polar, axis=0, keepdims=True)
    return polar.astype(np.float32).ravel()


def crop_lattice(img, margin=20, span=3):
    """Largest square patch spanning the dominant (single-domain) set of lattice peaks."""
    cols = peak_local_max(img, threshold_rel=0.25)
    _, idx = cKDTree(cols).query(cols, k=9)
    vecs = cols[idx[:, 1:]] - cols[:, None]
    ang = (np.arctan2(vecs[..., 0], vecs[..., 1]) % (np.pi / 4)).mean(axis=1)
    h, w = img.shape
    keep = (cols[:, 0] >= margin) & (cols[:, 0] < h - margin) & (cols[:, 1] >= margin) & (cols[:, 1] < w - margin)
    cols, ang = cols[keep], ang[keep]
    diff = ang - ang.mean()
    counts, edges = np.histogram(diff, bins=30)
    b0 = int(np.argmax(counts))
    bin_idx = np.digitize(diff, edges[1:-1])
    pts = cols[np.isin(bin_idx, np.arange(b0 - span, b0 + span))]
    d = squareform(pdist(pts))
    i, j = np.unravel_index(np.argmax(d), d.shape)
    r0, r1 = sorted((int(pts[i, 0]), int(pts[j, 0])))
    c0, c1 = sorted((int(pts[i, 1]), int(pts[j, 1])))
    r0, r1, c0, c1 = max(0, r0), min(h, r1 + 1), max(0, c0), min(w, c1 + 1)
    side = min(r1 - r0, c1 - c0)
    if side < 24:
        raise ValueError("lattice crop too small")
    return img[r0:r0 + side, c0:c0 + side]


def moments(img, r0=16, s=0.5):
    """Spot-free features: log aspect, shear, area, and a high/low shell ratio (sourceSize)."""
    h, w = img.shape
    P = np.abs(np.fft.fft2((img - img.mean()) * np.outer(np.hanning(h), np.hanning(w)))) ** 2
    fy, fx = np.fft.fftfreq(h)[:, None] * h, np.fft.fftfreq(w)[None] * w
    R = np.hypot(fy, fx)
    P = np.clip(P - P[R > 0.8 * min(h, w) / 2].mean(), 0, None)
    W = P * np.exp(-0.5 * (np.log((R + 1e-9) / r0) / s) ** 2)
    W /= W.sum()
    qxx, qyy, qxy = (W * fx * fx).sum(), (W * fy * fy).sum(), (W * fx * fy).sum()
    hi = np.log(P[(R > 1.6 * r0) & (R < 3 * r0)].sum() / P[(R > 0.6 * r0) & (R < 1.6 * r0)].sum())
    return [np.log(qyy / qxx), 2 * qxy / (qxx + qyy), 0.5 * np.log(qxx * qyy - qxy ** 2), hi]


def feat_haadf(img):
    """Flat vector: 4 moments (H1) followed by the 64x64 polar FFT map (H2). NaNs when the lattice crop fails."""
    try:
        sq = crop_lattice(img)
        m = moments(cv2.resize(sq, (64, 64), interpolation=cv2.INTER_LINEAR))
        arr = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(sq)))).astype(np.float32)
        n = arr.shape[0]
        polar = cv2.warpPolar(arr, (n, n), (n / 2, n / 2), n / 2, cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR)
        polar = polar / (polar.std() + 1e-6)
        polar = cv2.resize(polar, (64, 64), interpolation=cv2.INTER_LINEAR)
        return np.concatenate([np.asarray(m, np.float32), polar.astype(np.float32).ravel()])
    except Exception:
        return np.full(4 + 64 * 64, np.nan, np.float32)


# ---------------------------------------------------------------------------------------------------------------
# parameter spaces ("groups": one set of simulations, possibly feeding several networks)
# ---------------------------------------------------------------------------------------------------------------
def plain(names):
    return lambda th: {n: th[:, i] for i, n in enumerate(names)}


def decode_diff(th):  # (camLCal, e1, e2); (e1, e2) = ellip * (cos 2phi, sin 2phi): smooth near ellip = 0
    return {"camLCal": th[:, 0], "ellip": np.hypot(th[:, 1], th[:, 2]),
            "ellipAng": np.degrees(np.arctan2(th[:, 2], th[:, 1])) / 2}


@dataclass
class Group:
    name: str
    names: list
    lo: list
    hi: list
    decode: Callable
    sim_raw: Callable
    featurize: Callable
    real_raw: Callable
    valid: Callable = lambda th: np.ones(len(th), bool)


# README ranges (fit_these), not the wider priors of the first drafts. magCal enters the focal series as a nuisance
# dimension: the network marginalizes over it instead of assuming 1.0.
GROUPS = {
    "focal": Group("focal", ["CsUnc", "Cc", "dE", "convTEM", "magCal"], [0.8, 1.0, 0.3, 0.03, 0.92],
                   [2.8, 3.0, 1.2, 0.15, 1.08], plain(["CsUnc", "Cc", "dE", "convTEM", "magCal"]),
                   sim_focal, feat_focal, real_focal),
    "diff": Group("diff", ["camLCal", "e1", "e2"], [0.9, -0.04, -0.04], [1.1, 0.04, 0.04], decode_diff,
                  sim_diff, feat_diff, real_diff, valid=lambda th: np.hypot(th[:, 1], th[:, 2]) <= 0.04),
    "haadf": Group("haadf", ["sourceSize", "scanAspect", "scanShear", "magCal"], [0.4, 0.95, -3.0, 0.92],
                   [1.5, 1.05, 3.0, 1.08], plain(["sourceSize", "scanAspect", "scanShear", "magCal"]),
                   sim_haadf, feat_haadf, real_haadf),
}


# ---------------------------------------------------------------------------------------------------------------
# embedding networks (as in your scripts)
# ---------------------------------------------------------------------------------------------------------------
def b1(i, o):
    return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))


def b2(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 5, padding=2, padding_mode="circular"), nn.ReLU(), nn.MaxPool2d(2))


def net_focal():   # 87 -> 43 -> 21 -> 10
    return nn.Sequential(b1(5, 32), b1(32, 64), b1(64, 64), nn.Flatten(), nn.Linear(640, 128), nn.ReLU(), nn.Linear(128, 32))


def net_diff():    # (180, 128) -> (22, 16)
    return nn.Sequential(b2(1, 16), b2(16, 32), b2(32, 32), nn.Flatten(), nn.Linear(32 * 22 * 16, 128), nn.ReLU(),
                         nn.Linear(128, 64))


def net_polar():
    return nn.Sequential(b2(1, 16), b2(16, 32), b2(32, 32), nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                         nn.Linear(32 * 16, 128), nn.ReLU(), nn.Linear(128, 64))


@dataclass
class Task:
    name: str
    group: str
    view: Callable            # flat feature rows (n, D) -> array shaped for the network
    embed: Callable           # () -> nn.Module or None
    report: list              # [(profile field, tolerance)]
    scalar_norm: bool = False  # one mean/std for the whole map instead of per element


TASKS = [
    Task("focal", "focal", lambda X: X.reshape(-1, 5, 87), net_focal,
         [("CsUnc", 0.05), ("Cc", 0.15), ("dE", 0.08), ("convTEM", 0.015)]),
    Task("diff", "diff", lambda X: X.reshape(-1, 1, 180, 128), net_diff,
         [("camLCal", 0.005), ("ellip", 0.003), ("ellipAng", 5.0)], scalar_norm=True),
    Task("haadf_moments", "haadf", lambda X: X[:, :4], lambda: None,
         [("scanAspect", 0.005), ("scanShear", 0.3)]),
    Task("haadf_polar", "haadf", lambda X: X[:, 4:].reshape(-1, 1, 64, 64), net_polar,
         [("magCal", 0.005), ("sourceSize", 0.1)], scalar_norm=True),
]


# ---------------------------------------------------------------------------------------------------------------
# prior draws and cached simulation
# ---------------------------------------------------------------------------------------------------------------
BLOCK = 1000


def prior_theta(g, n, seed):
    """Deterministic in blocks, so growing n later reuses the cached rows."""
    out = []
    for b in range(math.ceil(n / BLOCK)):
        rng, rows = np.random.default_rng(seed * 1000 + b), []
        while sum(map(len, rows)) < BLOCK:
            t = rng.uniform(g.lo, g.hi, (2 * BLOCK, len(g.lo)))
            rows.append(t[g.valid(t)])
        out.append(np.concatenate(rows)[:BLOCK])
    return np.concatenate(out)[:n].astype(np.float32)


def cached_posterior(task, g, theta_tr, X_tr, args):
    MODEL_VERSION = "v1"
    key = hashlib.sha1(theta_tr.tobytes() + str(X_tr.shape).encode() + MODEL_VERSION.encode()).hexdigest()[:12]
    path = Path(args.cache) / f"model_{task.name}_{key}.pkl"
    if path.exists() and not args.retrain:
        print(f"  loaded trained model {path.name}")
        with open(path, "rb") as f:
            return pickle.load(f)
    post = train_npe(g, theta_tr, X_tr, task.embed())
    with open(path, "wb") as f:
        pickle.dump(post, f)
    print(f"  saved trained model {path.name}")
    return post

def load_or_simulate(g, n, cache, seed):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{g.name}_seed{seed}.npz"
    theta = prior_theta(g, n, seed)
    X = list(np.load(path)["X"]) if path.exists() else []
    t0 = time.time()
    for i in range(len(X), n):
        fields = g.decode(theta[i:i + 1])
        X.append(g.featurize(g.sim_raw({k: v[0] for k, v in fields.items()})))
        if (i + 1) % 100 == 0 or i + 1 == n:
            np.savez(path, X=np.stack(X))
            print(f"  [{g.name}] {i + 1}/{n} simulated, {time.time() - t0:.0f}s", flush=True)
    return theta, np.stack(X)[:n]


# ---------------------------------------------------------------------------------------------------------------
# NPE, decision rule, evaluation
# ---------------------------------------------------------------------------------------------------------------
def train_npe(g, theta, X, embed):
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform
    prior = BoxUniform(torch.tensor(g.lo, dtype=torch.float32), torch.tensor(g.hi, dtype=torch.float32))
    de = posterior_nn("nsf", embedding_net=embed if embed is not None else nn.Identity(), z_score_x="none")
    inf = NPE(prior, density_estimator=de, device="cpu")
    inf.append_simulations(torch.tensor(theta), torch.tensor(X, dtype=torch.float32)).train(
        training_batch_size=64, stop_after_epochs=20)
    return inf.build_posterior()


def draw(post, x, g, n):
    s = post.sample((n,), x=x, show_progress_bars=False).cpu().numpy()
    s = s[g.valid(s)]
    return s if len(s) >= 20 else post.sample((n,), x=x, show_progress_bars=False).cpu().numpy()


def best_point(v, tol, period=None):
    """The value that maximizes the expected score mean(exp(-|c - v| / tol)) over posterior samples v."""
    if period:
        cand = np.linspace(-period / 2, period / 2, 361)
        d = np.abs((cand[:, None] - v[None] + period / 2) % period - period / 2)
    else:
        cand = np.quantile(v, np.linspace(0.01, 0.99, 400))
        d = np.abs(cand[:, None] - v[None])
    return float(cand[np.exp(-d / tol).mean(1).argmax()])


def estimate(task, g, samples):
    dec = g.decode(samples)
    return {f: best_point(dec[f], tol, 180.0 if f == "ellipAng" else None) for f, tol in task.report}, dec


def evaluate(task, g, post, th_te, X_te, n_eval, n_post=300):
    sc, cov = defaultdict(list), defaultdict(list)
    for i in range(min(n_eval, len(th_te))):
        est, dec = estimate(task, g, draw(post, X_te[i:i + 1], g, n_post))
        tru = g.decode(th_te[i:i + 1])
        for f, tol in task.report:
            e = est[f] - tru[f][0]
            if f == "ellipAng":
                e = (e + 90) % 180 - 90
            sc[f].append(100 * math.exp(-abs(e) / tol))
            if f != "ellipAng":
                rank = (dec[f] < tru[f][0]).mean()
                cov[f].append(0.16 < rank < 0.84)
    print(f"  {'field':10s} {'held-out score':>14s} {'cover68':>8s}   (cover68 should be near 0.68)")
    for f, _ in task.report:
        c = f"{np.mean(cov[f]):.2f}" if cov[f] else "  -"
        print(f"  {f:10s} {np.mean(sc[f]):14.1f} {c:>8s}")


def run_task(task, g, theta, Xg, x_obs, args):
    ok = np.isfinite(Xg).all(1)
    idx = np.where(ok)[0]
    tr, te = idx[:-args.n_test], idx[-args.n_test:]
    print(f"\n== {task.name}: {len(tr)} train / {len(te)} test simulations ({(~ok).sum()} failed featurization)")
    Xv = task.view(Xg)
    if task.scalar_norm:
        mu, sd = Xv[tr].mean(), Xv[tr].std() + 1e-6
    else:
        mu, sd = Xv[tr].mean(0), Xv[tr].std(0) + 1e-6      # training statistics only; reused on the real data
    nz = lambda a: ((a - mu) / sd).astype(np.float32)
    post = cached_posterior(task, g, theta[tr], nz(Xv[tr]), args)

    evaluate(task, g, post, theta[te], nz(Xv[te]), args.n_eval)
    xo = nz(task.view(x_obs[None]))
    if not np.isfinite(xo).all():
        raise RuntimeError(f"{task.name}: features of the observed data are not finite (lattice crop failed?)")
    print(f"  observed data: max |z| = {np.abs(xo).max():.1f} relative to the training features (>~6 means out of range)")
    est, dec = estimate(task, g, draw(post, torch.tensor(xo), g, 5000))
    for f, _ in task.report:
        print(f"  {f:10s} -> {est[f]:.5g}   (posterior median {np.median(dec[f]):.5g}, std {dec[f].std():.3g})")
    return est


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------
def predictive_check(fit, real, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sim = {"focal": sim_focal(fit), "diff": sim_diff(fit), "haadf": sim_haadf(fit)}
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
    for k in range(5):
        ax[0].plot(radial_ps(real["focal"][k]), c=f"C{k}", lw=1)
        ax[0].plot(radial_ps(sim["focal"][k]), c=f"C{k}", ls="--", lw=1)
    ax[0].set_title("focal series log radial PS (solid real, dashed fit)")
    ax[1].plot(feat_diff(real["diff"]).reshape(180, 128).mean(0), label="real")
    ax[1].plot(feat_diff(sim["diff"]).reshape(180, 128).mean(0), "--", label="fit")
    ax[1].set_title("diffraction: angular-mean polar profile"), ax[1].legend()
    ax[2].imshow(real["haadf"], cmap="gray"), ax[2].set_title("HAADF real"), ax[2].axis("off")
    ax[3].imshow(sim["haadf"], cmap="gray"), ax[3].set_title("HAADF fit"), ax[3].axis("off")
    plt.tight_layout(), plt.savefig(path, dpi=110), plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-focal", type=int, default=500)   # ~1 s per simulation: the slow one
    ap.add_argument("--n-diff", type=int, default=1000)
    ap.add_argument("--n-haadf", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--only", default="focal,diff,haadf")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="mystery-A.profile.json")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    only = args.only.split(",")
    n_sim = {"focal": args.n_focal, "diff": args.n_diff, "haadf": args.n_haadf}

    # observed data: the real files, or a synthetic mystery with a known truth
    truth = None
    if args.selftest:
        fit = json.load(open(DATA / "README.json"))["fit_these"]
        r = np.random.default_rng(args.seed + 100)
        truth = {k: float(r.uniform(*v["allowed"])) for k, v in fit.items()}
        print("synthetic truth:", {k: round(v, 4) for k, v in truth.items()})
        raw = {k: GROUPS[k].sim_raw(truth) for k in only}
    else:
        raw = {k: GROUPS[k].real_raw() for k in only}
    obs = {k: GROUPS[k].featurize(raw[k]) for k in only}

    sims = {}
    for k in only:
        print(f"\nsimulating {k} ({n_sim[k]})")
        sims[k] = load_or_simulate(GROUPS[k], n_sim[k], Path(args.cache), args.seed)

    est = {}
    for task in TASKS:
        if task.group in only:
            theta, Xg = sims[task.group]
            est.update(run_task(task, GROUPS[task.group], theta, Xg, obs[task.group], args))

    prof = {**base(), **{k: round(v, 6) for k, v in est.items()}, "name": "Fitted twin of mystery-A"}
    json.dump(prof, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out} with {sorted(est)}")
    missing = {"CsUnc", "Cc", "dE", "convTEM", "magCal", "camLCal", "ellip", "ellipAng", "sourceSize",
               "scanAspect", "scanShear"} - set(est)
    if missing:
        print("not fitted (left at defaults, scores 0):", sorted(missing))
    if truth:
        from score_profile import score
        print(json.dumps(score(prof, truth), indent=1))
    if not args.no_plot and not missing and not truth:
        predictive_check({k: prof[k] for k in est}, raw, "predictive_check.png")


if __name__ == "__main__":
    main()
