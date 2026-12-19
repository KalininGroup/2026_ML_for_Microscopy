"""How many pixels wide is the dark band of the basement membrane?

Measures the grey-level dip across the membrane at 200 points along the
centre line of the hand-drawn mask of image Os80_IIb_05.
Read-only on data/. Writes results/profile_check_*.png and profile_check.csv.
Run from the repo root or from 1.11-membrane/.
"""
import os
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parent.parent

# The NOMAD dataset is not redistributed with this repository. Point
# LAMINA_DATA at your own copy (the folder that holds NOMAD/), or place it
# at <repo>/data/.  See README.md -> "Getting the data".
DATA_ROOT = Path(os.environ.get("LAMINA_DATA", ROOT / "data"))
DATA = DATA_ROOT / "NOMAD/TEM_nxs_files"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

ANNOT = DATA / "Os80_IIb_05_Basallamina.nxs"
CLEAN = DATA / "Os80_IIb_05.nxs"
EV1 = "entry1/measurement/event1/image1/image_2d"
EV2 = "entry1/measurement/event2/image1/image_2d"

N_POINTS = 200
END_MARGIN_PX = 20      # min distance to segment end / image border
DIR_RADIUS_PX = 15      # radius for local direction (PCA)
HALF_LEN_NM = 300       # profile goes +/- this far from the centre
STEP_PX = 0.25
EDGE_NM = 50            # outer part of each side used as background
MIN_DEPTH = 10          # grey levels
MIN_END_NM = 50         # minimum must be at least this far from the ends
RNG = np.random.default_rng(0)  # not used for sampling; kept for reproducibility


def load():
    with h5py.File(ANNOT, "r") as f:
        mask = f[EV2 + "/real"][:] > 0
        img_annot = f[EV1 + "/real"][:].astype(float)
        ax = f[EV1 + "/axis_i"][:]
    with h5py.File(CLEAN, "r") as f:
        img_clean = f[EV1 + "/real"][:].astype(float)
    px = float(np.median(np.diff(ax)))
    return mask, img_annot, img_clean, px


# ---------------------------------------------------------------- step 1
def zone_stats(img, zones):
    tex = img - ndi.gaussian_filter(img, 2)
    return {k: (img[z].mean(), tex[z].std()) for k, z in zones.items()}


def step1(mask, img_annot, img_clean):
    print("=== STEP 1: annotated vs clean image ===")
    same = np.array_equal(img_annot, img_clean)
    print(f"identical: {same}")
    print(f"mean |annot - clean|: {np.abs(img_annot - img_clean).mean():.3f} grey levels")
    diff = img_annot != img_clean
    print(f"pixels that differ: {diff.sum()}  "
          f"(of which inside mask: {(diff & mask).sum()}, mask size: {mask.sum()})")
    dil = ndi.binary_dilation(mask, iterations=4)
    zones = {"inside mask": mask, "4-px ring": dil & ~mask, "rest": ~dil}
    stats = {}
    for name, img in [("annotated", img_annot), ("clean", img_clean)]:
        s = zone_stats(img, zones)
        stats[name] = s
        print(f"\n{name}:")
        for k, (m, t) in s.items():
            print(f"  {k:12s} mean grey {m:7.2f}   texture std {t:6.3f}")
    ratio = {n: s["inside mask"][1] / s["4-px ring"][1] for n, s in stats.items()}
    print("\ntexture std ratio inside/ring:",
          ", ".join(f"{n} {r:.3f}" for n, r in ratio.items()))
    use = "clean"
    if ratio["clean"] < 0.85:
        print("WARNING: clean image also looks smoothed inside the mask")
        if ratio["annotated"] > ratio["clean"]:
            use = "annotated"
    print(f"-> using the {use} image from here on\n")
    return use


# ---------------------------------------------------------------- step 2
def trace_segments(skel):
    """Cut skeleton at branch points, return list of ordered (N,2) pixel paths."""
    k = np.ones((3, 3)); k[1, 1] = 0
    nb = ndi.convolve(skel.astype(int), k, mode="constant") * skel
    branch = skel & (nb > 2)
    branch = ndi.binary_dilation(branch, structure=np.ones((3, 3))) & skel
    segs_img = skel & ~branch
    lab, n = ndi.label(segs_img, structure=np.ones((3, 3)))
    segments, lost = [], 0
    for i in range(1, n + 1):
        pts = np.argwhere(lab == i)
        if len(pts) < 2:
            continue
        pset = {tuple(p) for p in pts}
        def nbrs(p):
            r, c = p
            return [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                    if (dr or dc) and (r + dr, c + dc) in pset]
        ends = [p for p in pset if len(nbrs(p)) == 1]
        start = min(ends) if ends else min(pset)
        path, seen, cur = [start], {start}, start
        while True:
            cand = [q for q in nbrs(cur) if q not in seen]
            if not cand:
                break
            # prefer 4-connected step, so corner pixels are not skipped badly
            cand.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
            cur = cand[0]
            path.append(cur); seen.add(cur)
        lost += len(pset) - len(path)
        segments.append(np.array(path))
    return segments, lost


def pick_points(segments, shape):
    H, W = shape
    cand = []  # (segment idx, index in path, eligible arc position)
    total = 0.0
    for si, p in enumerate(segments):
        step = np.r_[0, np.hypot(*np.diff(p, axis=0).T)]
        s = np.cumsum(step)
        L = s[-1]
        ok = (s >= END_MARGIN_PX) & (s <= L - END_MARGIN_PX)
        ok &= (p[:, 0] >= END_MARGIN_PX) & (p[:, 0] < H - END_MARGIN_PX)
        ok &= (p[:, 1] >= END_MARGIN_PX) & (p[:, 1] < W - END_MARGIN_PX)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        # cumulative eligible length, counted only over eligible steps
        el = np.cumsum(np.r_[0, np.diff(s[idx]) * (np.diff(idx) == 1)])
        for j, e in zip(idx, el):
            cand.append((si, j, total + e))
        total += el[-1] + 1.0
    pos = np.array([c[2] for c in cand])
    targets = np.linspace(pos[0], pos[-1], N_POINTS)
    k = np.clip(np.searchsorted(pos, targets), 0, len(pos) - 1)
    return [cand[i][:2] for i in k], total


def local_normal(path, j):
    p0 = path[j]
    near = path[np.hypot(*(path - p0).T) <= DIR_RADIUS_PX].astype(float)
    near -= near.mean(0)
    _, _, vt = np.linalg.svd(near, full_matrices=False)
    t = vt[0]                      # tangent (row, col)
    return np.array([-t[1], t[0]])  # normal


# ---------------------------------------------------------------- step 3
def crossing(t, prof, imin, level, direction):
    """Walk from the minimum until the profile reaches `level`; interpolate."""
    i = imin
    while 0 <= i + direction < len(prof):
        a, b = prof[i], prof[i + direction]
        if b >= level:
            frac = (level - a) / (b - a) if b != a else 0.0
            return t[i] + direction * frac * (t[1] - t[0])
        i += direction
    return None


def measure(prof, t_nm):
    edge = EDGE_NM
    bl = np.median(prof[t_nm <= t_nm[0] + edge])
    br = np.median(prof[t_nm >= t_nm[-1] - edge])
    imin = int(np.argmin(prof))
    vmin = prof[imin]
    dl, dr = bl - vmin, br - vmin
    r = dict(bg_left=bl, bg_right=br, depth_left=dl, depth_right=dr,
             depth=min(dl, dr), min_pos_nm=t_nm[imin], width_nm=np.nan,
             reason="")
    if min(dl, dr) < MIN_DEPTH:
        r["reason"] = "shallow"
    elif t_nm[imin] - t_nm[0] < MIN_END_NM or t_nm[-1] - t_nm[imin] < MIN_END_NM:
        r["reason"] = "min_near_end"
    else:
        xl = crossing(t_nm, prof, imin, vmin + dl / 2, -1)
        xr = crossing(t_nm, prof, imin, vmin + dr / 2, +1)
        if xl is None or xr is None:
            r["reason"] = "no_crossing"
        else:
            r["width_nm"] = xr - xl
    return r


def run_profiles(img, mask, px, segments, picks, dist):
    R = HALF_LEN_NM / px
    t_px = np.arange(-R, R + 1e-9, STEP_PX)
    t_nm = t_px * px
    rows, profs = [], []
    for si, j in picks:
        path = segments[si]
        r0, c0 = path[j]
        n = local_normal(path, j)
        coords = np.vstack([r0 + t_px * n[0], c0 + t_px * n[1]])
        prof = ndi.map_coordinates(img, coords, order=1, mode="nearest")
        m = measure(prof, t_nm)
        m.update(row=r0, col=c0, normal_r=n[0], normal_c=n[1],
                 mask_width_nm=(2 * dist[r0, c0] - 1) * px)
        rows.append(m); profs.append(prof)
    return rows, np.array(profs), t_nm


def summarize(rows, px, label):
    w = np.array([r["width_nm"] for r in rows])
    ok = ~np.isnan(w)
    reasons = {k: sum(r["reason"] == k for r in rows)
               for k in ("shallow", "min_near_end", "no_crossing")}
    print(f"[{label}] used {ok.sum()} / {len(rows)}; discarded: {reasons}")
    if ok.sum():
        q10, q50, q90 = np.percentile(w[ok], [10, 50, 90])
        print(f"[{label}] dip width median {q50:.1f} nm = {q50/px:.2f} px; "
              f"10-90%: {q10:.1f}-{q90:.1f} nm = {q10/px:.2f}-{q90/px:.2f} px")
    return w, ok


def main():
    mask, img_annot, img_clean, px = load()
    print(f"pixel size: {px:.4f} nm\n")
    use = step1(mask, img_annot, img_clean)
    img = img_clean if use == "clean" else img_annot

    print("=== STEP 2: skeleton and profiles ===")
    skel = skeletonize(mask)
    segments, lost = trace_segments(skel)
    picks, elig_len = pick_points(segments, mask.shape)
    print(f"skeleton pixels: {skel.sum()}, segments: {len(segments)}, "
          f"pixels not reached by tracing: {lost}")
    print(f"eligible centre-line length: {elig_len:.0f} px; "
          f"points: {len(picks)} (spacing ~{elig_len/len(picks):.1f} px)")
    dist = ndi.distance_transform_edt(mask)

    print("\n=== STEP 3: measurement ===")
    rows, profs, t_nm = run_profiles(img, mask, px, segments, picks, dist)
    w, ok = summarize(rows, px, use)

    bl = np.array([r["bg_left"] for r in rows])[ok]
    br = np.array([r["bg_right"] for r in rows])[ok]
    print(f"background (used profiles, mean): left {bl.mean():.1f}, right {br.mean():.1f}, "
          f"signed L-R {np.mean(bl-br):+.1f} (left/right here is the raw profile direction, before "
          f"any orientation; the side is later fixed per centre-line piece), "
          f"mean |L-R| {np.mean(np.abs(bl-br)):.1f}, median |L-R| {np.median(np.abs(bl-br)):.1f}")
    d = np.array([r["depth"] for r in rows])[ok]
    print(f"dip depth (smaller side), median: {np.median(d):.1f} grey levels")

    mw_all = (2 * dist[skel] - 1) * px
    mw_pts = np.array([r["mask_width_nm"] for r in rows])
    print(f"\nmask (brush) width, all skeleton pixels: median {np.median(mw_all):.1f} nm "
          f"= {np.median(mw_all)/px:.2f} px")
    print(f"mask (brush) width, at the 200 points:   median {np.median(mw_pts):.1f} nm "
          f"= {np.median(mw_pts)/px:.2f} px")

    # same measurement on the other image, only to see if the ink biases width
    other = img_annot if use == "clean" else img_clean
    if not np.array_equal(other, img):
        print()
        run2, _, _ = run_profiles(other, mask, px, segments, picks, dist)
        summarize(run2, px, "annotated" if use == "clean" else "clean")

    # ---- CSV
    import csv
    cols = ["row", "col", "normal_r", "normal_c", "width_nm", "depth",
            "depth_left", "depth_right", "bg_left", "bg_right", "min_pos_nm",
            "mask_width_nm", "reason"]
    with open(OUT / "profile_check.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{r[k]:.3f}" if isinstance(r[k], (float, np.floating)) else r[k])
                         for k in cols})

    # ---- figure 1: profiles
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for p in profs[ok]:
        ax.plot(t_nm, p, color="0.6", lw=0.4, alpha=0.4)
    ax.plot(t_nm, profs[ok].mean(0), color="k", lw=2.5, label=f"mean of {ok.sum()} profiles")
    ax.axvline(0, color="0.3", ls=":", lw=1)
    hw = np.median(mw_pts) / 2
    ax.axvspan(-hw, hw, color="tab:orange", alpha=0.12, label="median mask (brush) width")
    ax.set_xlabel("distance from mask centre line (nm)")
    ax.set_ylabel("grey level")
    ax.set_title(f"Os80_IIb_05 ({use} image): profiles across the membrane")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "profile_check_profiles.png", dpi=150)

    # ---- figure 2: histogram
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(w[ok], bins=np.arange(0, np.nanmax(w[ok]) + px, px / 2), color="tab:blue")
    ax.axvline(np.median(w[ok]), color="k", lw=1.5,
               label=f"median {np.median(w[ok]):.0f} nm = {np.median(w[ok])/px:.1f} px")
    ax.set_xlabel("dip width at half depth (nm)")
    ax.set_ylabel("number of profiles")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x / px, lambda x: x * px))
    sec.set_xlabel("pixels")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "profile_check_hist.png", dpi=150)
    print(f"\nsaved: results/profile_check_profiles.png, results/profile_check_hist.png, "
          f"results/profile_check.csv")


if __name__ == "__main__":
    main()
