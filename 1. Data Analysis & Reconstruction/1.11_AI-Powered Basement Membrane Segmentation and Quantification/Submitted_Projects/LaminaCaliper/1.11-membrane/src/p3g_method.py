"""P3g: training-free basement-membrane detector (ridge filter + geometric curve selection).

No neural network and no other learned component. Six parameters are grid-searched
leave-one-image-out on the 5 TRAIN images; TEST is never opened.
Criteria, written before the first run: results/p3g/criteria_p3g.json.

  python p3g_method.py smoke            TEM 17, sato, sigma 22 nm, 5 grid points, B=10
  python p3g_method.py run              prepare -> 5 folds (one fresh process each) -> evaluate -> figure
  python p3g_method.py fit --train ...  one fold; sees only the images named (called by `run`)
  python p3g_method.py evaluate | figure
"""
import argparse
import itertools
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.draw import line as draw_line
from skimage.morphology import skeletonize

import metric_v2 as M

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p3g"
CACHE = OUT / "cache"          # <id>/rank_<filter>_<sigma>.npy, gt.npy, img.npy  (filter maps, rebuildable)
EVALS = OUT / "evalcache"      # <id>.pkl: per-block hit counts of every grid point tried on that image
FOLDS = OUT / "folds"
from profile_check import DATA_ROOT   # honours the LAMINA_DATA env var
DATA = DATA_ROOT / "NOMAD/TEM_nxs_files"

TRAIN = ("11", "17", "26", "28", "38")
GROUPS = {"3.38 nm": ("17", "26"), "5.51 nm": ("11", "28", "38")}
NATIVE_PX = {"11": 5.51, "17": 3.38, "26": 3.38, "28": 5.51, "38": 5.51}
BASE = {"v6_published_old_protocol": 0.427, "same_old_target_current_protocol": 0.530,
        "P3d_thin_target": 0.738}

PX = M.PX_NM                   # 5.51 nm detection grid
TOL = 50                       # metric tolerance, nm
SEED = 0
B = 200
BLOCK_NM = 2000
WORKERS = 8

# ---- the six fitted parameters -------------------------------------------------
FILTERS = ("frangi", "sato", "meijering")                      # p1
SIGMAS = (8.0, 13.0, 22.0, 36.0, 60.0)                         # p2, nm
COARSE = dict(p3=(85.0, 93.0, 97.0), p4=(200.0, 600.0, 1800.0),
              p5=(0.001, 0.003, 0.009), p6=(60.0, 200.0, 600.0))
RANGE = dict(p3=(70.0, 99.5), p4=(50.0, 4000.0), p5=(0.0003, 0.03), p6=(20.0, 1500.0))
NAMES = ("p1_filter", "p2_sigma_nm", "p3_percentile", "p4_min_length_nm",
         "p5_max_curvature_per_nm", "p6_max_gap_nm")
Q_STEP, STEP = 1.5, 3.0 ** 0.5  # refinement half steps (for p3 the step acts on 100 - p3)
CAP_PER_FOLD = 4000             # 5 x 4000 = the 20 000 cap on grid evaluations

# ---- fixed constants (never varied; declared in the criteria file) ---------------
COS_TOL = float(np.cos(np.radians(30.0)))
HALF_PX = int(round(100.0 / PX))   # half window for tangents and curvature
BAND_NM = M.BRUSH_NM               # width used only for the clDice column


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def norm(x):
    return float(f"{x:.10g}")


# ------------------------------------------------------------------ leak guard
def install_guard(allowed):
    """Raise on any attempt to open: a file of an image not in `allowed`, a raw .nxs file,
    detector_*.py, or results/p3* other than this run's own p3g."""
    allowed = frozenset(allowed)

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = os.fsdecode(args[0])
        m = re.search(r"results/p3g/(?:cache|evalcache)/(\d\d)", p)
        if (p.endswith(".nxs") or "detector_" in p or re.search(r"results/p3(?!g)", p)
                or (m and m.group(1) not in allowed)):
            raise PermissionError(f"GUARD: refused to open {p} (allowed images {sorted(allowed)})")

    sys.addaudithook(hook)


# ------------------------------------------------------------------ stage 1: filter maps
def prepare_one(args):
    """Ridge responses of ONE image (no other image is involved). Stored as the rank of each
    pixel in its own response distribution (uint16), which is all a percentile threshold needs."""
    iid, filters, sigmas = args
    import h5py
    from skimage import filters as F
    ev1 = "entry1/measurement/event1/image1/image_2d"
    ev2 = "entry1/measurement/event2/image1/image_2d"
    tag = "Basallmina" if iid == "28" else "Basallamina"
    with h5py.File(DATA / f"Os80_IIb_{iid}_{tag}.nxs", "r") as f:
        mask = f[ev2 + "/real"][:] > 0
        ax = f[ev1 + "/axis_i"]
        px = float(np.median(np.diff(ax[:]))) * {"nm": 1.0, "um": 1000.0, "µm": 1000.0}[ax.attrs["units"]]
    with h5py.File(DATA / f"Os80_IIb_{iid}.nxs", "r") as f:
        img = f[ev1 + "/real"][:].astype(float)
    assert img.shape == mask.shape and abs(px - NATIVE_PX[iid]) < 0.02, (iid, px)
    z = px / PX

    def to_grid(a, order):
        if abs(z - 1) < 0.005:
            return a
        return ndi.zoom(a, z, order=order, grid_mode=True, mode="nearest")

    d = CACHE / iid
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "gt.npy", to_grid(mask.astype(np.uint8), 0) > 0)
    g = to_grid(img, 1)
    lo, hi = np.percentile(g, (1, 99))
    np.save(d / "img.npy", (np.clip((g - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
    for filt, s in itertools.product(filters, sigmas):
        fn = d / f"rank_{filt}_{s:g}.npy"
        if fn.exists():
            continue
        r = getattr(F, filt)(img, sigmas=[s / px], black_ridges=True)   # sigma in native pixels
        r = to_grid(r, 1)
        srt = np.sort(r, axis=None)
        rank = np.floor(np.searchsorted(srt, r, side="left") / r.size * 65535).astype(np.uint16)
        np.save(fn, rank)
    return iid, px, g.shape


def prepare(ids=TRAIN, filters=FILTERS, sigmas=SIGMAS):
    with Pool(min(4, len(ids))) as pool:
        for iid, px, shape in pool.map(prepare_one, [(i, filters, sigmas) for i in ids]):
            log(f"maps ready: TEM {iid}, native {px:.3f} nm/px, grid {shape}")


# ------------------------------------------------------------------ path tracing
N8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))   # 4-neighbours first
K8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)


def trace(sk):
    """Cut a skeleton at branch points into simple ordered pixel paths.
    Returns (paths, ends): ends[i] = (junction id at the start, at the end), 0 = free end."""
    nbr = ndi.convolve(sk.astype(np.uint8), K8, mode="constant")
    junc = ndi.binary_dilation(sk & (nbr >= 3), np.ones((3, 3))) & sk
    blob = ndi.label(junc, np.ones((3, 3)))[0]
    ys, xs = np.nonzero(sk & ~junc)
    pix = list(zip(ys.tolist(), xs.tolist()))
    left = set(pix)

    def walk(p):
        path = [p]
        left.discard(p)
        while True:
            y, x = path[-1]
            for dy, dx in N8:
                q = (y + dy, x + dx)
                if q in left:
                    break
            else:
                return np.array(path, np.int32)
            left.discard(q)
            path.append(q)

    starts = [p for p in pix if sum((p[0] + dy, p[1] + dx) in left for dy, dx in N8) <= 1]
    paths = [walk(p) for p in starts if p in left]
    paths += [walk(p) for p in pix if p in left]           # closed loops and leftovers
    H, W = sk.shape

    def touching(p):
        y, x = p
        return int(blob[max(y - 1, 0):min(y + 2, H), max(x - 1, 0):min(x + 2, W)].max())

    return paths, [(touching(p[0]), touching(p[-1])) for p in paths]


def tangent(Q, end):
    """Unit vector pointing OUT of the path at end 0 or 1, over HALF_PX."""
    Q = Q if end == 0 else Q[::-1]
    v = Q[0] - Q[min(HALF_PX, len(Q) - 1)]
    n = np.hypot(*v)
    return v / n if n > 0 else np.zeros(2)


def join_junctions(paths, ends):
    """At each junction keep the pairs of arms that continue straightest as one path."""
    at = {}
    for i, (a, b) in enumerate(ends):
        if len(paths[i]) < 2:
            continue
        for e, j in enumerate((a, b)):
            if j:
                at.setdefault(j, []).append((i, e, tangent(paths[i], e)))
    link = {}
    for lst in at.values():
        cand = []
        for (i, e, t), (j, f, u) in itertools.combinations(lst, 2):
            c = -float(t @ u)
            if i != j and c >= COS_TOL:
                cand.append((-c, (i, e), (j, f)))
        for _, a, b in sorted(cand):
            if a not in link and b not in link:
                link[a], link[b] = b, a
    done, out = set(), []

    def follow(i, e):
        seq = []
        while i not in done:
            done.add(i)
            seq.append(paths[i] if e == 0 else paths[i][::-1])
            if (i, 1 - e) not in link:
                break
            i, e = link[(i, 1 - e)]
        return np.concatenate(seq)

    for i in range(len(paths)):
        for e in (0, 1):
            if i not in done and (i, e) not in link:
                out.append(follow(i, e))
    out += [follow(i, 0) for i in range(len(paths)) if i not in done]
    return out


def resample(P):
    """Points every 1 px of arc along the pixel path P; returns (points, length in px)."""
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    t = np.arange(0, s[-1] + 1e-9, 1.0)
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], float(s[-1])


def curvature(Q):
    """Mean absolute turning angle per nm of arc."""
    w, n = HALF_PX, len(Q)
    if n >= 2 * w + 1:
        a, b, arc = Q[w:-w] - Q[:-2 * w], Q[2 * w:] - Q[w:-w], w
    elif n >= 5:
        m = n // 2
        a, b, arc = (Q[m] - Q[0])[None], (Q[-1] - Q[m])[None], (n - 1) / 2
    else:
        return 0.0
    den = np.hypot(*a.T) * np.hypot(*b.T)
    ok = den > 0
    if not ok.any():
        return 0.0
    cos = np.clip((a[ok] * b[ok]).sum(1) / den[ok], -1, 1)
    return float(np.arccos(cos).mean() / (arc * PX))


def with_jumps(P):
    """Pixels of a path, with straight lines drawn across junction gaps."""
    jumps = np.nonzero(np.abs(np.diff(P, axis=0)).max(1) > 1)[0]
    extra = [np.c_[draw_line(*P[k], *P[k + 1])] for k in jumps]
    return np.concatenate([P] + extra) if extra else P


# ------------------------------------------------------------------ per image
class ImageData:
    def __init__(self, iid):
        d = CACHE / iid
        self.id, self.dir = iid, d
        self.gt = np.load(d / "gt.npy")
        sk = M.skel(self.gt, PX)                       # the expert centreline the metric scores
        self.G = np.argwhere(sk)
        self.tree = cKDTree(self.G)
        # 2 um blocks of arc along the expert centreline
        comp = ndi.label(sk, np.ones((3, 3)))[0]
        blk = np.full(sk.shape, -1, np.int32)
        nb = 0
        for c in range(1, comp.max() + 1):
            one = comp == c
            chains = join_junctions(*trace(one))
            lens = [resample(p)[1] * PX for p in chains]
            for k, p in enumerate(chains):
                if lens[k] < BLOCK_NM / 2 and k != int(np.argmax(lens)):
                    continue                            # spurs take the block next to them
                s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))] * PX
                n = max(1, int(lens[k] / BLOCK_NM + 0.5))
                blk[p[:, 0], p[:, 1]] = nb + np.minimum((s // BLOCK_NM).astype(int), n - 1)
                nb += n
            todo = np.argwhere(one & (blk < 0))
            have = np.argwhere(one & (blk >= 0))
            if len(todo):
                j = cKDTree(have).query(todo)[1]
                blk[todo[:, 0], todo[:, 1]] = blk[have[j, 0], have[j, 1]]
        used, inv = np.unique(blk[self.G[:, 0], self.G[:, 1]], return_inverse=True)
        self.nb = len(used)
        self.gt_block = inv
        self.n_gt = np.bincount(inv, minlength=self.nb)
        full = np.zeros(sk.shape, np.int32)
        full[self.G[:, 0], self.G[:, 1]] = inv
        iy, ix = ndi.distance_transform_edt(~sk, return_distances=False, return_indices=True)
        self.block_map = full[iy, ix]                   # every pixel -> block of nearest expert pixel

    def rank(self, filt, sigma):
        return np.load(self.dir / f"rank_{filt}_{sigma:g}.npy", mmap_mode="r")


# ------------------------------------------------------------------ stages 2 and 3
def components(data, filt, sigma, pct):
    mask = data.rank(filt, sigma) >= int(np.ceil(pct / 100 * 65535))
    paths, ends = trace(skeletonize(mask))
    out = []
    for p in join_junctions(paths, ends):
        Q, L = resample(p)
        if L * PX < RANGE["p4"][0]:
            continue
        out.append((L * PX, curvature(Q), with_jumps(p), Q[0], Q[-1], tangent(Q, 0), tangent(Q, 1)))
    return out


def detect(comps, shape, p4, p5, p6):
    """Keep long, smooth-enough components and link their ends; returns the centreline image."""
    keep = [c for c in comps if c[0] >= p4 and c[1] <= p5]
    pred = np.zeros(shape, bool)
    if not keep:
        return pred
    P = np.concatenate([c[2] for c in keep])
    pred[P[:, 0], P[:, 1]] = True
    E = np.array([c[k] for c in keep for k in (3, 4)])
    T = np.array([c[k] for c in keep for k in (5, 6)])
    pairs = cKDTree(E).query_pairs(p6 / PX, output_type="ndarray")
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        g = E[b] - E[a]
        d = np.hypot(*g.T)
        u = g / np.maximum(d, 1e-9)[:, None]
        ok = np.where(d <= 3, -(T[a] * T[b]).sum(1) >= COS_TOL,
                      ((T[a] * u).sum(1) >= COS_TOL) & (-(T[b] * u).sum(1) >= COS_TOL))
        ok &= (a // 2) != (b // 2)
        a, b, d = a[ok], b[ok], d[ok]
        used = np.zeros(len(E), bool)
        for k in np.lexsort((b, a, d)):
            i, j = a[k], b[k]
            if not used[i] and not used[j]:
                used[i] = used[j] = True
                rr, cc = draw_line(*np.round(E[i]).astype(int), *np.round(E[j]).astype(int))
                pred[rr, cc] = True
    return pred


def count(data, pred):
    """Per-block counts behind metric_v2's F1: predicted pixels, predicted hits, expert hits."""
    out = np.zeros((3, data.nb), np.int32)
    P = np.argwhere(M.skel(pred, PX))
    if len(P) == 0:
        return out
    r = TOL / PX
    blk = data.block_map[P[:, 0], P[:, 1]]
    out[0] = np.bincount(blk, minlength=data.nb)
    out[1] = np.bincount(blk[data.tree.query(P)[0] <= r], minlength=data.nb)
    d = cKDTree(P).query(data.G)[0]
    out[2] = np.bincount(data.gt_block[d <= r], minlength=data.nb)
    return out


def f1(n_pred, hit_pred, hit_gt, n_gt):
    p = np.divide(hit_pred, n_pred, out=np.zeros(np.shape(n_pred), float), where=np.asarray(n_pred) > 0)
    r = hit_gt / n_gt
    return np.divide(2 * p * r, p + r, out=np.zeros(np.shape(p + r), float), where=(p + r) > 0)


def resamples(data, stream, b):
    """b block resamples of one image: (b, nb) multiplicities, shared by all grid points."""
    rng = np.random.default_rng([SEED, stream, int(data.id)])
    return rng.multinomial(data.nb, np.full(data.nb, 1 / data.nb), size=b).astype(float)


# ------------------------------------------------------------------ evaluation engine
_DATA = {}


def get_data(iid):
    if iid not in _DATA:
        _DATA[iid] = ImageData(iid)
    return _DATA[iid]


def task(args):
    iid, filt, sigma, pct, cheap = args
    data = get_data(iid)
    comps = components(data, filt, sigma, pct)
    return iid, {(filt, sigma, pct, p4, p5, p6): count(data, detect(comps, data.gt.shape, p4, p5, p6))
                 for p4, p5, p6 in cheap}


class Evaluator:
    def __init__(self, ids, pool):
        self.ids, self.pool = tuple(ids), pool
        self.data = {i: get_data(i) for i in ids}
        EVALS.mkdir(parents=True, exist_ok=True)
        self.store = {}
        for i in ids:
            fn = EVALS / f"{i}.pkl"
            self.store[i] = pickle.loads(fn.read_bytes()) if fn.exists() else {}

    def ensure(self, points):
        jobs = []
        for i in self.ids:
            groups = {}
            for p in points:
                if p not in self.store[i]:
                    groups.setdefault(p[:3], []).append(p[3:])
            jobs += [(i, *k, v) for k, v in groups.items()]
        if not jobs:
            return
        t0 = time.time()
        for n, (i, res) in enumerate(self.pool.imap_unordered(task, jobs), 1):
            self.store[i].update(res)
            if n % 100 == 0 or n == len(jobs):
                log(f"  {n}/{len(jobs)} map thresholds done, {time.time() - t0:.0f} s")
        for i in self.ids:
            (EVALS / f"{i}.pkl").write_bytes(pickle.dumps(self.store[i]))

    def objective(self, points, W=None):
        """Mean F1@50 over the images: shape (n_points,), or (b, n_points) under resamples W."""
        acc = 0
        for i in self.ids:
            d = self.data[i]
            C = np.stack([self.store[i][p] for p in points]).astype(float)   # (n, 3, nb)
            if W is None:
                n_pred, hp, hg = C.sum(-1).T
                acc = acc + f1(n_pred, hp, hg, d.n_gt.sum())
            else:
                n_pred, hp, hg = (W[i] @ C[:, k, :].T for k in range(3))
                acc = acc + f1(n_pred, hp, hg, (W[i] @ d.n_gt)[:, None])
        return acc / len(self.ids)


def coarse_points():
    return [(a, b, c, d, e, g) for a, b, c, d, e, g in itertools.product(
        FILTERS, SIGMAS, COARSE["p3"], COARSE["p4"], COARSE["p5"], COARSE["p6"])]


def around(name, v):
    """v one refinement half step down, v, one half step up (clipped to the allowed range)."""
    if name == "p3":
        vals = [100 - (100 - v) * Q_STEP, v, 100 - (100 - v) / Q_STEP]
    else:
        vals = [v / STEP, v, v * STEP]
    lo, hi = RANGE[name]
    return [norm(min(max(x, lo), hi)) for x in vals]


def refine_points(w):
    return [w[:2] + c for c in itertools.product(*[around(n, v) for n, v in zip(("p3", "p4", "p5", "p6"), w[2:])])]


def neighbours(x, k):
    """Points that differ from x only in parameter index k (1..5), one step away."""
    if k == 1:
        j = SIGMAS.index(x[1])
        vals = [SIGMAS[i] for i in (j - 1, j + 1) if 0 <= i < len(SIGMAS)]
    else:
        vals = [v for v in around(("p3", "p4", "p5", "p6")[k - 2], x[k]) if v != x[k]]
    return [x[:k] + (v,) + x[k + 1:] for v in vals]


# ------------------------------------------------------------------ one fold
def fit_fold(ev, b):
    """Fit the six parameters using ONLY the images held by `ev`, then bootstrap the fit."""
    coarse = coarse_points()
    done = set(coarse)
    ev.ensure(coarse)
    obj = ev.objective(coarse)
    w0 = coarse[int(np.argmax(obj))]
    R = [p for p in refine_points(w0) if p not in set(coarse)]
    ev.ensure(R)
    done.update(R)
    cand = coarse + R
    obj = ev.objective(cand)
    best = cand[int(np.argmax(obj))]
    top = float(obj.max())
    n_tied = int((obj >= top - 1e-12).sum())
    active = {}
    for k in range(1, 6):
        nb = neighbours(best, k)
        ev.ensure(nb)
        done.update(nb)
        active[NAMES[k]] = bool(np.any(np.abs(ev.objective(nb) - top) >= 0.001))
    log(f"point fit: {best}  train F1 {top:.4f}  tied points {n_tied}")

    W = {i: resamples(ev.data[i], 1, b) for i in ev.ids}
    bc = ev.objective(coarse, W)                      # (b, 1215)
    win = bc.argmax(1)
    order = sorted(set(win.tolist()), key=lambda k: (-(win == k).sum(), k))
    refined, new = {}, []
    for k in order:
        R = refine_points(coarse[k])
        extra = [p for p in R if p not in done]
        if len(done) + len(extra) > CAP_PER_FOLD:
            continue
        done.update(extra)
        new += extra
        refined[k] = [p for p in R if p not in set(coarse)]
    log(f"bootstrap: {len(order)} distinct coarse winners, {len(new)} new refinement points")
    ev.ensure(new)
    draws = [coarse[k] for k in win]
    for k, R in refined.items():
        rows = np.nonzero(win == k)[0]
        if not R:
            continue
        br = ev.objective(R, {i: W[i][rows] for i in ev.ids})
        for n, r in enumerate(rows):
            if br[n].max() > bc[r, k]:
                draws[r] = R[int(br[n].argmax())]
    return dict(best=list(best), train_f1=top, n_tied=n_tied, active=active,
                draws=[list(d) for d in draws], n_grid_evaluations=len(done),
                n_distinct_winners=len(order),
                reps_without_own_refinement=int(sum(int(k) not in refined for k in win)))


def cmd_fit(train, b):
    install_guard(train)
    log(f"fold fit: args train={train} B={b} seed={SEED}")
    for other in sorted(set(TRAIN) - set(train)):
        try:
            open(CACHE / other / "gt.npy", "rb")
            raise SystemExit(f"guard did not fire for {other}")
        except PermissionError as e:
            log("guard self-test OK:", str(e).split(" (")[0].replace(str(ROOT), "."))
    t0 = time.time()
    with Pool(WORKERS, initializer=install_guard, initargs=(train,)) as pool:
        res = fit_fold(Evaluator(train, pool), b)
    assert "h5py" not in sys.modules, "raw data reader loaded inside the fit process"
    res.update(train=list(train), seconds=time.time() - t0)
    FOLDS.mkdir(parents=True, exist_ok=True)
    fn = FOLDS / f"fit_train_{'_'.join(train)}.json"
    fn.write_text(json.dumps(res))
    log(f"fold done in {res['seconds']:.0f} s, {res['n_grid_evaluations']} grid points; wrote {fn.name}")


# ------------------------------------------------------------------ held-out evaluation
def predict(iid, x):
    d = get_data(iid)
    return d, detect(components(d, x[0], x[1], x[2]), d.gt.shape, *x[3:])


def cmd_evaluate():
    import pandas as pd
    rows, prow, boots, preds = [], [], {}, {}
    fits = {}
    for held in TRAIN:
        train = [i for i in TRAIN if i != held]
        fit = json.loads((FOLDS / f"fit_train_{'_'.join(train)}.json").read_text())
        assert fit["train"] == train
        fits[held] = fit
        x = tuple(fit["best"])
        d, pred = predict(held, x)
        preds[held] = pred
        C = count(d, pred).astype(float)
        n_pred, hp, hg = C.sum(-1)
        m = M.centreline_f1(pred, d.gt, PX, TOL)                    # the agreed metric, unchanged
        assert abs(float(f1(n_pred, hp, hg, d.n_gt.sum())) - m["f1"]) < 1e-9 or not np.isfinite(m["f1"])
        score = 0.0 if not np.isfinite(m["f1"]) else m["f1"]
        W = resamples(d, 2, B)
        boots[held] = f1(W @ C[0], W @ C[1], W @ C[2], W @ d.n_gt)
        band = ndi.distance_transform_edt(~pred) <= (BAND_NM / PX) / 2
        lo, hi = np.percentile(boots[held], (2.5, 97.5))
        rows.append(dict(held_out=f"TEM {held}", pixel_nm=NATIVE_PX[held], **dict(zip(NAMES, x)),
                         f1_50=score, f1_lo=lo, f1_hi=hi,
                         cldice_band84=M.cl_dice(band, d.gt, PX), cldice_thin=M.cl_dice(pred, d.gt, PX),
                         precision=m["precision"], recall=m["recall"],
                         area_ratio_band84=M.area_ratio(band, d.gt),
                         train_f1=fit["train_f1"], tied_points=fit["n_tied"], blocks=d.nb,
                         grid_evaluations=fit["n_grid_evaluations"], fit_seconds=round(fit["seconds"])))
        for k, name in enumerate(NAMES):
            vals = [dr[k] for dr in fit["draws"]]
            if k == 0:
                u, c = np.unique(vals, return_counts=True)
                prow.append(dict(held_out=f"TEM {held}", parameter=name, point_fit=x[0],
                                 boot_median=u[c.argmax()], p2_5="", p97_5="",
                                 boot_share_of_point_choice=float(np.mean([v == x[0] for v in vals]))))
            else:
                q = np.percentile(vals, (2.5, 50, 97.5))
                prow.append(dict(held_out=f"TEM {held}", parameter=name, point_fit=x[k],
                                 boot_median=q[1], p2_5=q[0], p97_5=q[2],
                                 boot_share_of_point_choice=float(np.mean(np.isclose(vals, x[k])))))
    F = pd.DataFrame(rows)
    P = pd.DataFrame(prow)
    F.to_csv(OUT / "p3g_folds.csv", index=False)
    P.to_csv(OUT / "p3g_bootstrap_params.csv", index=False)
    np.savez_compressed(OUT / "p3g_predictions.npz", **{k: v for k, v in preds.items()})

    mean_boot = np.mean([boots[i] for i in TRAIN], axis=0)
    mlo, mhi = np.percentile(mean_boot, (2.5, 97.5))
    mean = float(F.f1_50.mean())
    S = [dict(quantity="F1@50 mean of 5 folds (spans both pixel groups; G8a)", value=mean, lo=mlo, hi=mhi),
         dict(quantity="F1@50 median of 5 folds", value=float(F.f1_50.median()))]
    groups = {}
    for g, ids in GROUPS.items():
        v = F.f1_50[F.held_out.isin([f"TEM {i}" for i in ids])]
        gb = np.mean([boots[i] for i in ids], axis=0)
        groups[g] = float(v.mean())
        S.append(dict(quantity=f"F1@50 mean, {g} group", value=groups[g],
                      lo=np.percentile(gb, 2.5), hi=np.percentile(gb, 97.5)))
    params = {}
    for k, name in enumerate(NAMES[1:], 1):
        v = F[name].to_numpy(float)
        spread = float(v.max() - v.min())
        cv = float(v.std(ddof=1) / v.mean())
        sub = P[P.parameter == name]
        width = (sub.p97_5.astype(float) - sub.p2_5.astype(float)).to_numpy()
        act = [fits[i]["active"][name] for i in TRAIN]
        degenerate = bool(np.isclose(spread, 0) and np.allclose(width, 0))
        narrower = int((width < spread - 1e-12).sum())
        ii = bool(all(act)) if degenerate else narrower == 5
        params[name] = dict(cv=cv, spread=spread, widths=width.tolist(), folds_narrower=narrower,
                            degenerate=degenerate, inactive_folds=int(5 - sum(act)),
                            i=bool(cv <= 0.30), ii=ii)
        S.append(dict(quantity=f"CV across folds, {name}", value=cv))
        S.append(dict(quantity=f"spread across folds (max-min), {name}", value=spread))
        S.append(dict(quantity=f"median within-fold bootstrap range, {name}", value=float(np.median(width))))
        S.append(dict(quantity=f"folds with range narrower than spread (of 5), {name}", value=narrower))
    q = 100 - F.p3_percentile.to_numpy(float)
    S.append(dict(quantity="CV across folds, kept fraction 100-p3 (not gated)", value=float(q.std(ddof=1) / q.mean())))
    mode = F.p1_filter.mode()[0]
    S.append(dict(quantity=f"p1 modal filter = {mode}; folds disagreeing", value=int((F.p1_filter != mode).sum())))
    for k, v in BASE.items():
        S.append(dict(quantity=f"baseline: {k}", value=v))
    pd.DataFrame(S).to_csv(OUT / "p3g_summary.csv", index=False)

    gates = dict(
        G8a=dict(passed=bool(mean >= 0.530), mean_f1=mean, ci=[float(mlo), float(mhi)]),
        G8b=dict(passed=bool(all(p["i"] and p["ii"] for p in params.values())), params=params,
                 p1_mode=mode, p1_disagreeing=int((F.p1_filter != mode).sum())),
        G8c=dict(passed=bool(all(v >= 0.30 for v in groups.values())), groups=groups),
        G8d=dict(passed=True, note="declared; fit processes run under the open() guard"),
        G8e=dict(passed=True, note="one fresh process per fold, given only its 4 training ids"),
        comparison_with_0530="INCONCLUSIVE" if mlo <= 0.530 <= mhi else ("above" if mlo > 0.530 else "below"),
        total_grid_evaluations=int(sum(f["n_grid_evaluations"] for f in fits.values())),
        reps_without_own_refinement={i: fits[i]["reps_without_own_refinement"] for i in TRAIN})
    gates["decision"] = "GO" if all(gates[g]["passed"] for g in ("G8a", "G8b", "G8c", "G8d", "G8e")) else "NO-GO"
    (OUT / "p3g_gates.json").write_text(json.dumps(gates, indent=1))
    log("mean F1", round(mean, 4), "CI", np.round([mlo, mhi], 4).tolist(), "groups",
        {k: round(v, 4) for k, v in groups.items()})
    log("gates", {g: gates[g]["passed"] for g in ("G8a", "G8b", "G8c", "G8d", "G8e")}, gates["decision"])


# ------------------------------------------------------------------ figure 22
def cmd_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    F = pd.read_csv(OUT / "p3g_folds.csv")
    preds = np.load(OUT / "p3g_predictions.npz")
    blue, orange = np.array([42, 120, 214]) / 255, np.array([235, 104, 52]) / 255
    ink, muted = "#0b0b0b", "#52514e"
    fig = plt.figure(figsize=(17, 10.5), facecolor="#fcfcfb")
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.55], wspace=0.06, hspace=0.12,
                          left=0.01, right=0.99, top=0.91, bottom=0.07)
    order = ["17", "26", "11", "28", "38"]
    for n, iid in enumerate(order):
        ax = fig.add_subplot(gs[n // 3, n % 3])
        img = np.load(CACHE / iid / "img.npy") / 255.0
        d = get_data(iid)
        rgb = np.repeat(img[..., None], 3, axis=2)
        exp = np.zeros(img.shape, bool)
        exp[d.G[:, 0], d.G[:, 1]] = True
        band = ndi.distance_transform_edt(~exp) <= TOL / PX
        rgb[band] = 0.55 * rgb[band] + 0.45 * blue
        line = ndi.binary_dilation(M.skel(preds[iid], PX), iterations=3)
        rgb[line] = orange
        ax.imshow(rgb, interpolation="antialiased")
        h, w = img.shape
        bar = 2000 / PX
        ax.add_patch(plt.Rectangle((w * 0.03, h * 0.87), bar + w * 0.04, h * 0.11, color="white", zorder=3))
        ax.plot([w * 0.05, w * 0.05 + bar], [h * 0.955] * 2, color=ink, lw=4, solid_capstyle="butt", zorder=4)
        ax.text(w * 0.05 + bar / 2, h * 0.935, "2 µm", color=ink, ha="center", va="bottom", fontsize=9, zorder=4)
        r = F[F.held_out == f"TEM {iid}"].iloc[0]
        ax.set_title(f"TEM {iid}  ({NATIVE_PX[iid]} nm/px)   F1 = {r.f1_50:.2f}", color=ink, fontsize=11)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    ax.legend(handles=[plt.Line2D([], [], color=orange, lw=3, label="line found by the method\n(image not used in fitting)"),
                       plt.Rectangle((0, 0), 1, 1, color=blue, alpha=0.6, label="within 50 nm of the\nexpert's line")],
              loc="center", frameon=False, fontsize=11, labelcolor=ink)
    ax = fig.add_subplot(gs[:, 3])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.045, pos.y0 + 0.03, pos.width - 0.05, pos.height - 0.06])
    x = [0, 1, 2.6, 3.6, 4.6]
    r = F.set_index("held_out").loc[[f"TEM {i}" for i in order]]
    ax.bar(x, r.f1_50, width=0.72, color=orange, zorder=2)
    ax.errorbar(x, r.f1_50, yerr=[np.maximum(r.f1_50 - r.f1_lo, 0), np.maximum(r.f1_hi - r.f1_50, 0)],
                fmt="none", ecolor=ink, elinewidth=1.4, capsize=4, zorder=3)
    for xi, v, hi in zip(x, r.f1_50, r.f1_hi):
        ax.text(xi, max(v, hi) + 0.015, f"{v:.2f}", ha="center", color=ink, fontsize=10)
    for y, ls, lab in ((0.530, "--", "U-Net, old target: 0.530 (mean of 5)"),
                       (0.738, "-", "best U-Net, P3d: 0.738 (mean of 5)")):
        ax.axhline(y, color=muted, ls=ls, lw=1.4, zorder=1)
        ax.text(5.05, y + 0.008, lab, ha="right", va="bottom", color=muted, fontsize=9)
    ax.set_xticks(x, [f"TEM {i}" for i in order])
    for xc, t in ((0.5, "3.38 nm/px"), (3.6, "5.51 nm/px")):
        ax.text(xc, -0.075, t, transform=ax.get_xaxis_transform(), ha="center", color=muted, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.6, 5.2)
    ax.set_ylabel("F1 within 50 nm (1 = perfect)", color=ink)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Score on each held-out image\n(whiskers: 95% interval from 2 µm blocks)", color=ink, fontsize=11)
    fig.suptitle("Training-free membrane finder (ridge filter + geometry rules, 6 fitted numbers), "
                 "each image scored with parameters fitted on the other four", color=ink, fontsize=13)
    fig.savefig(OUT / "figure22_method_vs_model.png", dpi=130)
    log("wrote", OUT / "figure22_method_vs_model.png")


# ------------------------------------------------------------------ drivers
def cmd_smoke():
    log("SMOKE args", sys.argv[1:], "seed", SEED)
    t = time.time()
    prepare(ids=("17",), filters=("sato",), sigmas=(22.0,))
    log(f"prepare {time.time() - t:.1f} s")
    t = time.time()
    d = get_data("17")
    log(f"load {time.time() - t:.1f} s; blocks {d.nb}, expert centreline {len(d.G)} px")
    C = []
    for pct in (85.0, 89.0, 93.0, 95.0, 97.0):
        t = time.time()
        comps = components(d, "sato", 22.0, pct)
        t1 = time.time()
        pred = detect(comps, d.gt.shape, 600.0, 0.003, 200.0)
        t2 = time.time()
        c = count(d, pred)
        m = M.centreline_f1(pred, d.gt, PX, TOL)
        v = float(f1(*c.sum(-1), d.n_gt.sum()))
        assert abs(v - m["f1"]) < 1e-9 or not np.isfinite(m["f1"]), (v, m)
        C.append(c)
        log(f"p3={pct}: {len(comps)} components, F1 {v:.3f} (metric_v2 agrees); "
            f"trace {t1 - t:.2f} s, select+link {t2 - t1:.2f} s, score {time.time() - t2:.2f} s")
    W = resamples(d, 1, 10)
    C = np.array(C, float)
    boot = f1(*(W @ C[:, k, :].T for k in range(3)), (W @ d.n_gt)[:, None])
    log("B=10 bootstrap range per point:", np.round(boot.max(0) - boot.min(0), 3).tolist())


def cmd_run():
    log("RUN args", sys.argv[1:], "seed", SEED, "B", B, "workers", WORKERS)
    assert (OUT / "criteria_p3g.json").exists()
    shutil.rmtree(EVALS, ignore_errors=True)        # own cache; rebuilt from scratch every run
    shutil.rmtree(FOLDS, ignore_errors=True)
    t0 = time.time()
    prepare()
    for held in TRAIN:
        train = [i for i in TRAIN if i != held]     # only these ids are handed to the fit process
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "fit", "--train", *train], check=True)
    cmd_evaluate()
    cmd_figure()
    log(f"END, total {time.time() - t0:.0f} s; outputs in {OUT}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "run", "fit", "evaluate", "figure", "prepare"])
    ap.add_argument("--train", nargs="+")
    ap.add_argument("--b", type=int, default=B)
    a = ap.parse_args()
    if a.cmd == "fit":
        assert a.train and set(a.train) <= set(TRAIN) and len(a.train) == 4
        cmd_fit(a.train, a.b)
    else:
        {"smoke": cmd_smoke, "run": cmd_run, "evaluate": cmd_evaluate,
         "figure": cmd_figure, "prepare": prepare}[a.cmd]()
