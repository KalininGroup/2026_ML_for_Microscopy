"""Stage 1 of the nanometre check: SEPARATION along the detector's out-of-fold centreline against
SEPARATION along the expert line, on matched stretches, with a random-line null control.

Nothing is trained or fitted and no model is run: the detector's probability maps of the held-out
images are read from results/p3d_target/maps/. TRAIN images only; TEST 39/44/46 are never opened.
Criteria (written before the first run): results/nm_check/criteria_nm.json.

  python nm_check_v1.py --smoke     TEM 17, 20 positions, 5 random lines -> results/nm_check/smoke/
  python nm_check_v1.py             full pass (all 5 TRAIN images, 50 random lines)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")        # one core per worker process

import argparse
import json
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.draw import line as draw_line
from skimage.transform import rescale

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "app"))
import core                                                     # noqa: E402
import metric_v2 as M                                           # noqa: E402
import verify_core as vc                                        # noqa: E402
import separation as sep                                        # noqa: E402
from profile_all import CASES, load                             # noqa: E402
from profile_check import END_MARGIN_PX, trace_segments         # noqa: E402

ROOT = HERE.parent
P3D = ROOT / "results" / "p3d_target"
OUT = ROOT / "results" / "nm_check"

SEED = 0
TRAIN = ("17", "26", "11", "28", "38")               # 3.38 nm group first, then 5.51 nm
GROUP = {"17": "3.38 nm", "26": "3.38 nm", "11": "5.51 nm", "28": "5.51 nm", "38": "5.51 nm"}
DET_PX = 5.51
MATCH_NM = 50.0
STEP_NM = 25.0
MIN_PIECE_PX = vc.MIN_SEG_PX                          # 40 native px, as for the expert line
HAND_NM = 200.0                                       # vertex spacing standing in for a hand-drawn line
N_RANDOM = 50
CLEAR_NM = 300.0
MAX_AIR = 0.05
TRIES = 2000
MIN_SPLIT_NM = 500.0
GATE_NM, GATE_PCT, GATE_REJ = 7.0, 10, 10.0
MAIN = "V1@3000"
# name -> (variant, w, checkpoint, random control?)
SOURCES = {MAIN: ("V1", 1.0, 3000, True), "V2w0.3@3000": ("V2", 0.3, 3000, True),
           "V1@2500": ("V1", 1.0, 2500, False), "V1@3500": ("V1", 1.0, 3500, False)}
WORKERS = 8


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ images and lines
@lru_cache(maxsize=None)
def image(n):
    """(clean image, expert mask, px_nm) of one TRAIN image at native resolution."""
    assert n in TRAIN, f"TEM {n} is not a TRAIN image"
    annot, clean = [(a, c) for nm, a, c in CASES if nm == f"TEM {n}"][0]
    mask, img, _, px = load(annot, clean)
    return img, mask, px


def to_grid_mask(mask, px):
    """Expert mask on the 5.51 nm detection grid (same as detector_v3.to_det)."""
    f = px / DET_PX
    if abs(f - 1) < 1e-3:
        return mask.astype(bool), px
    mk = rescale(mask.astype(float), f, order=1, anti_aliasing=False) > 0.5
    return mk, px * mask.shape[0] / mk.shape[0]


def native_xy(rc, shape5, shape):
    """(row, col) pixels of the detection grid -> (x, y) native pixels, pixel centres aligned."""
    scale = np.array([shape[0] / shape5[0], shape[1] / shape5[1]])
    return ((np.asarray(rc, float) + 0.5) * scale - 0.5)[:, ::-1]


def fold_threshold(variant, w, ck, n):
    D = pd.read_csv(P3D / "p3d.csv")
    d = D[(D.variant == variant) & (D.fold == f"TEM {n}") & (D.image == f"TEM {n}")
          & (D.checkpoint == ck) & (D.seed == 1) & (D.role == "heldout")]
    if variant == "V2":
        d = d[np.isclose(d.w, w)]
    assert len(d) == 1, (variant, w, ck, n, len(d))
    return float(d.fitted_threshold.iloc[0]), float(d.F1_50.iloc[0])


def detector_skeleton(source, n):
    """Skeleton (5.51 nm grid) of the out-of-fold prediction for image n, and the check that
    the stored map with its stored threshold reproduces the published held-out F1@50."""
    variant, w, ck, _ = SOURCES[source]
    tag = "V1_w1" if variant == "V1" else f"V2_w{w:g}"
    prob = np.load(P3D / "maps" / f"{tag}_f{n}_s1_it{ck}_TEM_{n}.npy")     # f{n}: fold without n
    img, mask, px = image(n)
    m5, p5 = to_grid_mask(mask, px)
    assert prob.shape == m5.shape
    thr, f1_pub = fold_threshold(variant, w, ck, n)
    pred = prob >= thr
    sk = M.skel(pred, p5)
    f1 = M.centreline_f1(pred, m5, p5, 50)["f1"]
    assert abs(f1 - f1_pub) < 2e-3, f"{source} TEM {n}: F1 {f1:.4f} from the stored map, {f1_pub:.4f} in p3d.csv"
    return sk, p5, dict(threshold=thr, f1_50=f1, f1_50_published=f1_pub)


def long_enough(polys):
    return [p for p in polys if len(p) > 1 and core.arc_length(p)[-1] >= MIN_PIECE_PX]


def expert_lines(n):
    return vc.skeleton_polylines(image(n)[1])


def detector_lines(source, n):
    """(raw pieces, info): skeleton pixel paths in native pixels."""
    sk, p5, info = detector_skeleton(source, n)
    img = image(n)[0]
    segments, _ = trace_segments(sk)
    return long_enough([native_xy(p, sk.shape, img.shape) for p in segments]), info


def hand_like(polys, px):
    """One vertex every 200 nm of arc plus the end point, straight segments between them."""
    return [vc.resample(p, HAND_NM / px) for p in polys]


def cut_to(polys, length_px):
    """First length_px of arc (smoke run only)."""
    out, left = [], length_px
    for p in polys:
        s = core.arc_length(p)
        if left <= 0:
            break
        if s[-1] > left:
            t = np.r_[np.arange(0, left, 1.0), left]
            p = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
        out.append(p)
        left -= s[-1]
    return out


def length_um(polys, px):
    return float(sum(core.arc_length(p)[-1] for p in polys)) * px / 1000


# ------------------------------------------------------------------ measurement and matching
def measure(n, polys):
    """core.measure_lines; only what is needed afterwards. Empty result if nothing is measurable."""
    img, _, px = image(n)
    empty = dict(xy=np.zeros((0, 2)), normal=np.zeros((0, 2)), line=np.zeros(0, int),
                 pos_um=np.zeros(0), used=np.zeros(0, bool), sep=np.zeros(0))
    if not polys:
        return empty
    try:
        r = core.measure_lines(img, px, polys, step_nm=STEP_NM)
    except ValueError:
        return empty
    return dict(xy=r["xy"], normal=r["normal_xy"], line=r["line"], pos_um=r["pos_um"],
                used=r["used"], sep=r["sep_nm"])


def match(L, A, px):
    """For every position of L the nearest position of A; kept if within MATCH_NM.
    Returns (indices into L, indices into A, distances nm)."""
    if not len(L["xy"]) or not len(A["xy"]):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    d, j = cKDTree(A["xy"] * px).query(L["xy"] * px)
    i = np.flatnonzero(d <= MATCH_NM)
    return i, j[i], d[i]


def med(x):
    return float(np.median(x)) if len(x) else np.nan


def own_median(L):
    return med(L["sep"][L["used"]])


def compare(L, A, px):
    """Every number of one line L against the expert line A, on matched positions."""
    i, j, _ = match(L, A, px)
    both = L["used"][i] & A["used"][j]
    sl, sa = L["sep"][i][both], A["sep"][j][both]
    n_l, n_a = len(L["used"]), len(A["used"])
    return dict(
        median_L=med(sl), median_A=med(sa), diff_signed=med(sl) - med(sa),
        gap=abs(med(sl) - med(sa)), med_abs_paired=med(np.abs(sl - sa)),
        n_positions=n_l, n_pairs=len(i), n_pairs_both=int(both.sum()),
        matched_um=len(i) * STEP_NM / 1000,
        matched_pct_of_L=100 * len(i) / n_l if n_l else np.nan,
        matched_pct_of_A=100 * len(np.unique(j)) / n_a if n_a else np.nan,
        rej_L_pct=100 * float(np.mean(~L["used"][i])) if len(i) else np.nan,
        rej_A_pct=100 * float(np.mean(~A["used"][j])) if len(j) else np.nan,
        rej_L_whole_pct=100 * float(np.mean(~L["used"])) if n_l else np.nan,
        rej_A_whole_pct=100 * float(np.mean(~A["used"])) if n_a else np.nan,
        own_median_L=own_median(L), own_median_A=own_median(A))


# ------------------------------------------------------------------ random lines
def air_mask(img, px):
    """detector_v4's air rule: brighter than median + 2 noise sigma AND 200 nm SD < 1 sigma."""
    BIN = 4                                             # detector_v4.BIN
    H, W = img.shape
    B = img[:H // BIN * BIN, :W // BIN * BIN].reshape(H // BIN, BIN, W // BIN, BIN).mean((1, 3))
    sig = sep.noise_px(img)
    win = int(round(200 / (px * BIN))) | 1
    mu = ndi.uniform_filter(B, win)
    sd = np.sqrt(np.clip(ndi.uniform_filter(B * B, win) - mu * mu, 0, None))
    air = (B > np.median(img) + 2 * sig) & (sd < sig)
    air = np.repeat(np.repeat(air, BIN, 0), BIN, 1)
    return np.pad(air, ((0, H - air.shape[0]), (0, W - air.shape[1])), mode="edge")


@lru_cache(maxsize=None)
def placement_masks(n):
    img, mask, px = image(n)
    forbidden = ndi.distance_transform_edt(~mask) * px < CLEAR_NM
    m = END_MARGIN_PX
    forbidden[:m], forbidden[-m:], forbidden[:, :m], forbidden[:, -m:] = True, True, True, True
    return forbidden, air_mask(img, px)


def place(poly, forbidden, air, rng):
    """Random rotation + mirror + translation of one polyline (logic of p3b2_null.place).
    Returns (vertices x,y, pixel rows, pixel cols) or None."""
    H, W = forbidden.shape
    p = poly - poly.mean(0)
    for _ in range(TRIES):
        a = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = p * np.array([1, rng.choice([-1, 1])]) @ R.T
        lo, hi = -q.min(0), np.array([W - 1, H - 1]) - q.max(0)
        if (hi <= lo).any():
            continue
        q = q + rng.uniform(lo, hi)
        v = np.rint(q).astype(int)
        if forbidden[v[:, 1], v[:, 0]].any():          # cheap test on the vertices first
            continue
        seg = [draw_line(r0, c0, r1, c1) for (c0, r0), (c1, r1) in zip(v[:-1], v[1:])]
        rr, cc = np.concatenate([s[0] for s in seg]), np.concatenate([s[1] for s in seg])
        if forbidden[rr, cc].any() or air[rr, cc].mean() > MAX_AIR:
            continue
        return q, rr, cc
    return None


def random_lines(n, templates, rng):
    """Every piece of B placed once (split in halves if it will not fit), pieces not overlapping."""
    forbidden, air = placement_masks(n)
    px = image(n)[2]
    blocked = forbidden.copy()
    queue = sorted(templates, key=lambda p: -core.arc_length(p)[-1])
    out = []
    while queue:
        t = queue.pop(0)
        hit = place(t, blocked, air, rng)
        if hit is None:
            s = core.arc_length(t)
            if s[-1] * px / 2 >= MIN_SPLIT_NM:
                half = s[-1] / 2
                mid = np.array([np.interp(half, s, t[:, 0]), np.interp(half, s, t[:, 1])])
                queue = [np.vstack([t[s < half], mid]), np.vstack([mid, t[s > half]])] + queue
            continue
        q, rr, cc = hit
        out.append(q)
        r0, c0 = max(rr.min() - 8, 0), max(cc.min() - 8, 0)
        sl = (slice(r0, rr.max() + 9), slice(c0, cc.max() + 9))
        here = np.zeros(blocked[sl].shape, bool)
        here[rr - r0, cc - c0] = True
        blocked[sl] |= ndi.binary_dilation(here, iterations=6)
    return out


def random_draw(args):
    n, source, k, templates = args
    rng = np.random.default_rng([SEED, int(n), list(SOURCES).index(source), k])
    lines = random_lines(n, templates, rng)
    px = image(n)[2]
    r = measure(n, lines)
    return k, r, length_um(lines, px)


# ------------------------------------------------------------------ run
def run_image(n, pool, smoke, cache):
    img, mask, px = image(n)
    log(f"TEM {n}: {px:.3f} nm/px ({GROUP[n]})")
    a_lines = expert_lines(n)
    A = measure(n, a_lines)
    rows, pairs, randoms = [], [], []
    for source, (_, _, _, with_null) in SOURCES.items():
        if smoke and source != MAIN:
            continue
        raw_lines, info = detector_lines(source, n)
        sm_lines = hand_like(raw_lines, px)
        if smoke:
            sm_lines, raw_lines = cut_to(sm_lines, 20 * STEP_NM / px), cut_to(raw_lines, 20 * STEP_NM / px)
        B, Braw = measure(n, sm_lines), measure(n, raw_lines)
        c, cr = compare(B, A, px), compare(Braw, A, px)
        row = dict(image=f"TEM {n}", px_nm=round(px, 4), group=GROUP[n], source=source, **info,
                   traced_um_A=length_um(a_lines, px), traced_um_B=length_um(sm_lines, px),
                   traced_um_B_raw=length_um(raw_lines, px), **c,
                   **{f"raw_{k}": v for k, v in cr.items()
                      if k not in ("own_median_A", "rej_A_whole_pct", "n_pairs_both")})
        log(f"  {source}: F1 {info['f1_50']:.3f} (published {info['f1_50_published']:.3f}); matched "
            f"{c['matched_um']:.2f} um ({c['matched_pct_of_L']:.0f}% of B, {c['matched_pct_of_A']:.0f}% of A); "
            f"A {c['median_A']:.1f}, B {c['median_L']:.1f} (raw {cr['median_L']:.1f}), |diff| {c['gap']:.1f} nm")
        if source == MAIN:
            i, j, d = match(B, A, px)
            pairs.append(pd.DataFrame(dict(
                image=f"TEM {n}", px_nm=round(px, 4), b_index=i, arc_um_B=B["pos_um"][i],
                arc_um_A=A["pos_um"][j], match_dist_nm=d, sep_A=A["sep"][j], sep_B=B["sep"][i],
                used_A=A["used"][j], used_B=B["used"][i])))
            np.savez_compressed(cache / f"lines_{n}.npz",
                                **{f"A_{k}": v for k, v in A.items()},
                                **{f"B_{k}": v for k, v in B.items()},
                                **{f"raw_{k}": v for k, v in Braw.items()})
        if with_null:
            t0 = time.time()
            n_draw = 5 if smoke else N_RANDOM
            jobs = [(n, source, k, sm_lines) for k in range(n_draw)]
            geo, gaps = {}, []
            for k, R, um in pool.imap(random_draw, jobs):
                m = own_median(R)
                gaps.append(abs(m - c["median_A"]))
                randoms.append(dict(image=f"TEM {n}", px_nm=round(px, 4), source=source, draw=k,
                                    median_sep=m, median_A_matched=c["median_A"], gap=abs(m - c["median_A"]),
                                    diff_signed=m - c["median_A"], n_positions=len(R["used"]),
                                    n_used=int(R["used"].sum()), length_um=um))
                geo.update({f"{k}_{key}": v for key, v in R.items()})
            if source == MAIN:
                np.savez_compressed(cache / f"random_{n}.npz", **geo)
            g = np.array(gaps, float)
            g = g[np.isfinite(g)]
            p10, p50, p90 = np.percentile(g, [GATE_PCT, 50, 90]) if len(g) else (np.nan,) * 3
            meds = [r["median_sep"] for r in randoms if r["source"] == source]
            row.update(random_n=len(g), random_gap_p10=p10, random_gap_p50=p50, random_gap_p90=p90,
                       random_median_p10=np.nanpercentile(meds, 10), random_median_p50=np.nanmedian(meds),
                       random_median_p90=np.nanpercentile(meds, 90),
                       random_length_pct=100 * np.mean([r["length_um"] for r in randoms if r["source"] == source])
                       / row["traced_um_B"],
                       random_rej_pct=100 * (1 - sum(r["n_used"] for r in randoms if r["source"] == source)
                                             / max(sum(r["n_positions"] for r in randoms if r["source"] == source), 1)))
            log(f"    random lines: gap p10/p50/p90 {p10:.1f}/{p50:.1f}/{p90:.1f} nm, "
                f"medians {row['random_median_p50']:.1f} nm, placed {row['random_length_pct']:.0f}% of B's length, "
                f"rejected {row['random_rej_pct']:.0f}% ({time.time() - t0:.0f} s)")
        rows.append(row)
    return rows, pairs, randoms


def gates(S):
    """Pre-registered rules applied mechanically to one source's rows."""
    out = {}
    for _, r in S.iterrows():
        defined = np.isfinite(r.gap)
        out[r.image] = dict(
            G13a=bool(defined and r.gap <= GATE_NM),
            G13b=bool(defined and r.gap < r.random_gap_p10) if "random_gap_p10" in S else None,
            G13c=bool(defined and r.rej_L_pct - r.rej_A_pct <= GATE_REJ),
            gap_nm=float(r.gap), random_gap_p10_nm=float(r.get("random_gap_p10", np.nan)),
            rej_B_minus_A_points=float(r.rej_L_pct - r.rej_A_pct))
    verdict = {g: all(v[g] for v in out.values()) if all(v[g] is not None for v in out.values()) else None
               for g in ("G13a", "G13b", "G13c")}
    return dict(per_image=out, all_images=verdict)


# ------------------------------------------------------------------ figure 25
COL = dict(A="#eb6834", B="#2a78d6", H="#008300", R="#8a8985", ink="#0b0b0b", muted="#52514e", bg="#fcfcfb")


def style(ax):
    ax.set_facecolor(COL["bg"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)


def x_labels(ax, images):
    ax.set_xticks(range(len(images)))
    ax.set_xticklabels([f"TEM {n}\n{GROUP[n]}/px" for n in images])
    k = sum(GROUP[n] == "3.38 nm" for n in images)
    if 0 < k < len(images):
        ax.axvline(k - 0.5, color=COL["muted"], lw=0.8, ls=":")


def figure25(S, pairs, randoms, path):
    images = [n for n in TRAIN if f"TEM {n}" in set(S.image)]
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 9.5), facecolor=COL["bg"],
                               gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.32))
    for x, n in enumerate(images):
        r = S[S.image == f"TEM {n}"].iloc[0]
        meds = randoms[(randoms.image == f"TEM {n}") & (randoms.source == MAIN)].median_sep.dropna()
        v = a.violinplot(meds, [x], widths=0.7, showextrema=False)
        for body in v["bodies"]:
            body.set_facecolor(COL["R"]); body.set_alpha(0.35); body.set_edgecolor("none")
        a.fill_between([x - 0.28, x + 0.28], r.median_A - GATE_NM, r.median_A + GATE_NM,
                       color=COL["A"], alpha=0.18, lw=0)
        a.plot(x - 0.13, r.median_A, "o", ms=9, color=COL["A"], mec=COL["bg"], mew=1.5)
        a.plot(x + 0.13, r.median_L, "D", ms=8, color=COL["B"], mec=COL["bg"], mew=1.5)
        a.annotate(f"gap {r.gap:.1f}\nrandom p10 {r.random_gap_p10:.1f}", (x, 0.02),
                   xycoords=("data", "axes fraction"), ha="center", fontsize=8, color=COL["muted"])
        d = pairs[(pairs.image == f"TEM {n}") & pairs.used_A & pairs.used_B]
        d = (d.sep_B - d.sep_A).to_numpy()
        rng = np.random.default_rng(SEED)
        b.plot(x + rng.uniform(-0.22, 0.22, len(d)), d, ".", ms=3, color=COL["B"], alpha=0.35)
        if len(d):
            q = np.percentile(d, [25, 50, 75])
            b.vlines(x + 0.3, q[0], q[2], color=COL["ink"], lw=2)
            b.plot(x + 0.3, q[1], "o", ms=6, color=COL["ink"])
    handles = [plt.Line2D([], [], marker="o", ls="", color=COL["A"], ms=9, label="expert line"),
               plt.Line2D([], [], marker="D", ls="", color=COL["B"], ms=8, label="detector line (never saw the image)"),
               plt.Rectangle((0, 0), 1, 1, color=COL["A"], alpha=0.18, label="expert ±7 nm (pass zone)"),
               plt.Rectangle((0, 0), 1, 1, color=COL["R"], alpha=0.35, label="50 random lines (their medians)")]
    a.legend(handles=handles, frameon=False, fontsize=8, ncol=4, loc="upper center")
    lo, hi = a.get_ylim()
    a.set_ylim(lo - 0.14 * (hi - lo), hi + 0.12 * (hi - lo))
    a.set_ylabel("median SEPARATION on matched stretches (nm)")
    a.set_title("A. Same stretch of membrane: expert line, detector line, and lines placed at random", loc="left")
    b.axhspan(-GATE_NM, GATE_NM, color=COL["A"], alpha=0.18, lw=0)
    b.axhline(0, color=COL["ink"], lw=0.8)
    b.set_ylabel("detector minus expert, place by place (nm)")
    b.set_title("B. Every matched pair (25 nm apart; black: median and middle half)", loc="left")
    for ax in (a, b):
        style(ax); x_labels(ax, images); ax.set_xlim(-0.6, len(images) - 0.4)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=COL["bg"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    crit = json.loads((OUT / "criteria_nm.json").read_text())
    assert crit["written_before_running"]
    out = OUT / "smoke" if args.smoke else OUT
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("start nm_check_v1", "args", sys.argv[1:], "seed", SEED, "output", out)
    rows, pairs, randoms = [], [], []
    with Pool(WORKERS) as pool:
        for n in (("17",) if args.smoke else TRAIN):
            r, p, q = run_image(n, pool, args.smoke, cache)
            rows += r; pairs += p; randoms += q
    S = pd.DataFrame(rows)
    P = pd.concat(pairs, ignore_index=True)
    R = pd.DataFrame(randoms)
    S.to_csv(out / "stage1_summary.csv", index=False, float_format="%.4f")
    P.to_csv(out / "stage1_pairs.csv", index=False, float_format="%.4f")
    R.to_csv(out / "random_medians.csv", index=False, float_format="%.4f")
    G = {s: gates(S[S.source == s].dropna(axis=1, how="all")) for s in S.source.unique()}
    G["note"] = f"only {MAIN} is gated; the other sources are descriptive"
    (out / "gates_stage1.json").write_text(json.dumps(G, indent=1))
    figure25(S[S.source == MAIN], P, R, out / "figure25_nm_check.png")
    log("gates", MAIN, G[MAIN]["all_images"])
    log(f"end nm_check_v1, {time.time() - t0:.0f} s; files in {out}: stage1_summary.csv, stage1_pairs.csv, "
        "random_medians.csv, gates_stage1.json, figure25_nm_check.png, cache/")


if __name__ == "__main__":
    main()
