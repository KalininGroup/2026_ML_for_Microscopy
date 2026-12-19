"""P3b2: can SEPARATION rule b tell membrane from tissue? Null lines, readable fraction,
per-pixel distance of the extra area, template match.

  python p3b2_null.py                                  # all 5 TRAIN images, 10 null draws, figure 13b
  python p3b2_null.py --only "TEM 38" --draws 1 --out DIR   # smoke run, writes only to DIR

Criteria and definitions: results/p3b_diag/p3b2_criteria.json (written before the first run).
TEST images are never loaded.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.draw import line as draw_line
from skimage.morphology import skeletonize
from skimage.transform import resize

import detector_v5_rf as C
import separation as sep
from profile_check import trace_segments, pick_points, run_profiles, END_MARGIN_PX

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
P3 = RES / "p3_v6"
DIAG = RES / "p3b_diag"
FIG = RES / "figures_final" / "13b_null_control.png"
SEED = 0
THR = 0.9
DILATE_NM = 50
FAR_NM = 100
MIN_LEN_NM = 500
CLEAR_NM = 300
TISSUE_SHARE = 0.95
TRIES = 2000
DRAWS = 10
GROUPS = {"3.38": ["TEM 17", "TEM 26"], "5.51": ["TEM 11", "TEM 28", "TEM 38"]}
WINDOWS = {"r": 300, "r150": 150}
REASONS = ["no_min_left", "no_min_right", "fit_fail_left", "fit_fail_right", "shallow_left",
           "shallow_right", "lines_crossed"]
S8 = np.ones((3, 3))


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "[P3B2]", *a, flush=True)


def group_of(name):
    return next(g for g, names in GROUPS.items() if name in names)


# ---------------------------------------------------------------- masks
def load_image(name):
    assert name in C.TRAIN, f"{name} is not a TRAIN image"
    img, mask, px = C.load_native(name)
    img5, mask5, px5 = C.to5(img, mask, px)
    prob = np.load(P3 / f"oof_plain_{name.replace(' ', '_')}.npy")
    assert prob.shape == mask5.shape
    pred5 = C.clean(prob >= THR, px5)
    pred = resize(pred5.astype(float), img.shape, order=0, anti_aliasing=False) > 0.5
    dist = ndi.distance_transform_edt(~mask) * px
    extra = pred & (dist > DILATE_NM)
    return dict(name=name, img=img, mask=mask, pred=pred, px=px, dist=dist, extra=extra)


def isolated_masks(d):
    """PRIMARY: extra pixels > 100 nm from annotation, per pixel. SECONDARY: P3b's component rule.
    Both keep only components with a centre line > 500 nm."""
    px, dist, extra = d["px"], d["dist"], d["extra"]

    def long_only(b, keep_extra=None):
        lab, n = ndi.label(b, structure=S8)
        if n == 0:
            return b
        ids = np.arange(1, n + 1)
        keep = np.asarray(ndi.sum(skeletonize(b), lab, ids)) * px > MIN_LEN_NM
        if keep_extra is not None:
            keep &= keep_extra(lab, ids)
        return np.r_[False, keep][lab]

    pixel = long_only(extra & (dist > FAR_NM))
    comp = long_only(extra, lambda lab, ids: np.asarray(ndi.minimum(dist, lab, ids)) > FAR_NM)
    return pixel, comp


def air_mask(img, px):
    """detector_v4's air rule: brighter than median + 2 noise sigma AND 200 nm SD < 1 sigma."""
    from detector_v4 import BIN
    H, W = img.shape
    B = img[:H // BIN * BIN, :W // BIN * BIN].reshape(H // BIN, BIN, W // BIN, BIN).mean((1, 3))
    sig = sep.noise_px(img)
    win = int(round(200 / (px * BIN))) | 1
    mu = ndi.uniform_filter(B, win)
    sd = np.sqrt(np.clip(ndi.uniform_filter(B * B, win) - mu * mu, 0, None))
    air = (B > np.median(img) + 2 * sig) & (sd < sig)
    air = np.repeat(np.repeat(air, BIN, 0), BIN, 1)
    return np.pad(air, ((0, H - air.shape[0]), (0, W - air.shape[1])), mode="edge")


def rbc_mask(img, px):
    """detector_v4's red-cell rule (dark and smooth, region > 1 um^2). Used only for a post-hoc column."""
    from detector_v4 import BIN
    H, W = img.shape
    B = img[:H // BIN * BIN, :W // BIN * BIN].reshape(H // BIN, BIN, W // BIN, BIN).mean((1, 3))
    sig = sep.noise_px(img)
    pb = px * BIN
    win = int(round(200 / pb)) | 1
    mu = ndi.uniform_filter(B, win)
    sd = np.sqrt(np.clip(ndi.uniform_filter(B * B, win) - mu * mu, 0, None))
    lab, n = ndi.label((B < np.median(img) - sig) & (sd < sig))
    big = np.zeros(n + 1, bool)
    big[1:] = ndi.sum(lab > 0, lab, np.arange(1, n + 1)) > 1e6 / pb ** 2
    rbc = np.repeat(np.repeat(big[lab], BIN, 0), BIN, 1)
    return np.pad(rbc, ((0, H - rbc.shape[0]), (0, W - rbc.shape[1])), mode="edge")


# ---------------------------------------------------------------- null lines
def arc_nm(path, px):
    return float(np.hypot(*np.diff(path, axis=0).T).sum() * px)


def place(path, forbidden, air, rng):
    """Random rotation + mirror + translation of an ordered pixel path; None if no try fits."""
    H, W = forbidden.shape
    p = path - path.mean(0)
    for _ in range(TRIES):
        a = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = p * np.array([1, rng.choice([-1, 1])]) @ R.T
        lo, hi = -q.min(0), np.array([H - 1, W - 1]) - q.max(0)
        if (hi <= lo).any():
            continue
        q = np.round(q + rng.uniform(lo, hi)).astype(int)
        if forbidden[q[:, 0], q[:, 1]].any():       # cheap test on the vertices first
            continue
        rr, cc = [], []
        for (r0, c0), (r1, c1) in zip(q[:-1], q[1:]):
            r, c = draw_line(r0, c0, r1, c1)
            rr.append(r)
            cc.append(c)
        rr, cc = np.concatenate(rr), np.concatenate(cc)
        if forbidden[rr, cc].any() or air[rr, cc].mean() > 1 - TISSUE_SHARE:
            continue
        return rr, cc
    return None


def null_mask(templates, forbidden, air, px, rng):
    """One draw: every annotated segment placed once (split in halves if it will not fit)."""
    out = np.zeros(forbidden.shape, bool)
    blocked = forbidden.copy()
    queue = sorted(templates, key=len, reverse=True)
    wanted = sum(arc_nm(t, px) for t in templates)
    placed, pieces, splits = 0.0, 0, 0
    while queue:
        t = queue.pop(0)
        hit = place(t.astype(float), blocked, air, rng)
        if hit is None:
            if arc_nm(t, px) / 2 >= MIN_LEN_NM:
                queue = [t[:len(t) // 2], t[len(t) // 2:]] + queue
                splits += 1
            continue
        out[hit] = True
        r0, c0 = max(hit[0].min() - 8, 0), max(hit[1].min() - 8, 0)
        sl = (slice(r0, hit[0].max() + 9), slice(c0, hit[1].max() + 9))
        blocked[sl] |= ndi.binary_dilation(out[sl], iterations=6)   # later lines cannot touch
        placed += arc_nm(t, px)
        pieces += 1
    return out, dict(length_placed_pct=100 * placed / wanted, pieces=pieces, splits=splits)


# ---------------------------------------------------------------- sampling and scoring
def sample(d, mask):
    """separation.analyse_arrays' sampling, keeping the oriented profile of every point."""
    if not mask.any():
        return [], np.zeros((0, len(sep.GRID)))
    img, px = d["img"], d["px"]
    sep.RULE = "b"
    segments, _ = trace_segments(skeletonize(mask))
    picks, _ = pick_points(segments, mask.shape)
    olds, profs, t_nm = run_profiles(img, mask, px, segments, picks, ndi.distance_transform_edt(mask))
    rows, oriented = [], []
    for ro, prof in zip(olds, profs):
        sgn = -1.0 if ro["bg_right"] > ro["bg_left"] else 1.0
        raw = lambda x, prof=prof, sgn=sgn: np.interp(sgn * np.asarray(x), t_nm, prof)
        m = sep.measure(raw, px, sep.point_noise(img, ro["row"], ro["col"], px), rule="b")
        rows.append(dict(row=ro["row"], col=ro["col"], sep=m["sep"], reason=m["reason"],
                         readable=m["reason"] == ""))
        oriented.append(raw(sep.GRID))
    return rows, np.array(oriented)


def pearson(profs, template, half):
    w = np.abs(sep.GRID) <= half
    a = profs[:, w] - profs[:, w].mean(1, keepdims=True)
    b = template[w] - template[w].mean()
    return a @ b / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-12)


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie)."""
    neg = np.sort(neg)
    less = np.searchsorted(neg, pos, "left")
    leq = np.searchsorted(neg, pos, "right")
    return float((less + leq).mean() / (2 * len(neg)))


def summarise(name, source, P):
    r = dict(image=name, group_nm=group_of(name), source=source, n_sampled=len(P),
             n_readable=int(P.readable.sum()) if len(P) else 0)
    r["readable_pct"] = 100 * r["n_readable"] / len(P) if len(P) else np.nan
    outside = P[~P.in_rbc] if len(P) else P
    r["pct_points_in_rbc_posthoc"] = 100 * P.in_rbc.mean() if len(P) else np.nan
    r["readable_pct_outside_rbc_posthoc"] = 100 * outside.readable.mean() if len(outside) else np.nan
    for k in REASONS:
        r[f"reject_{k}"] = int(P.reason.str.split("+").map(lambda x: k in x).sum()) if len(P) else 0
    for col, src in (("sep", P[P.readable] if len(P) else P), ("r", P), ("r150", P), ("r_tem05", P)):
        v = src[col] if len(src) else pd.Series(dtype=float)
        r[f"{col}_median"], r[f"{col}_q25"], r[f"{col}_q75"] = v.median(), v.quantile(0.25), v.quantile(0.75)
    return r


# ---------------------------------------------------------------- figure
def figure(P, T, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grey = "#191919", "#666666"
    show = [("annotated", "#257de0", "-", "annotated membrane"),
            ("isolated", "#00b894", "-", "isolated prediction (> 100 nm)"),
            ("null_lines", "#f47230", "-", "random lines (null)")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), facecolor="white",
                           gridspec_kw=dict(width_ratios=[1, 0.9, 1]))
    for i, (g, names) in enumerate(GROUPS.items()):
        G = P[P.image.isin(names)]
        for j, (col, bins, xlab) in enumerate((("sep", np.arange(20, 301, 10), "SEPARATION, nm (readable points)"),
                                               (None, None, None),
                                               ("r", np.linspace(-1, 1, 41), "correlation with annotated template"))):
            a = ax[i, j]
            a.spines[["top", "right"]].set_visible(False)
            a.tick_params(colors=grey, labelsize=8)
            if col is None:
                x = np.arange(len(names))
                for k, (s, c, _, lab) in enumerate(show):
                    v = [T[(T.image == n) & (T.source == s)].readable_pct.iloc[0] for n in names]
                    a.bar(x + (k - 1) * 0.27, v, 0.25, color=c)
                    for xx, vv in zip(x + (k - 1) * 0.27, v):
                        a.text(xx, vv + 1.5, f"{vv:.0f}", ha="center", color=ink, fontsize=8)
                a.set_xticks(x, names)
                a.set_ylim(0, 100)
                a.set_ylabel("readable profiles, %", color=ink, fontsize=9)
                continue
            for s, c, ls, lab in show:
                v = G[(G.source == s) & (G.readable if col == "sep" else True)][col].values
                if len(v):
                    a.hist(v, bins, weights=np.full(len(v), 100 / len(v)), histtype="step", lw=1.8,
                           color=c, ls=ls, label=lab)
            a.set_xlabel(xlab, color=ink, fontsize=9)
            a.set_ylabel("% per bin", color=ink, fontsize=9)
        ax[i, 0].set_title(f"{g} nm/px ({', '.join(n[4:] for n in names)}): SEPARATION", loc="left", fontsize=10)
        ax[i, 1].set_title("readable fraction", loc="left", fontsize=10)
        ax[i, 2].set_title("template score", loc="left", fontsize=10)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.99, 0.965))
    fig.suptitle("Null control: annotated membrane, isolated predictions and random tissue lines (TRAIN images)",
                 x=0.01, ha="left", color=ink, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def null_overlays(keeps, path):
    """By-eye check of where the null lines of draw 0 landed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    colors = ("#257de0", "#00b894", "#f47230")
    fig, ax = plt.subplots(2, 3, figsize=(18, 12), facecolor="white")
    for a, k in zip(ax.ravel(), keeps):
        rgb = np.repeat(np.clip(k["img"] / 255, 0, 1)[..., None], 3, axis=2)
        for m, c in ((k["pred"], colors[1]), (k["mask"], colors[0])):
            rgb[m] = 0.55 * rgb[m] + 0.45 * np.array(to_rgb(c))
        rgb[ndi.binary_dilation(k["null0"], iterations=3)] = to_rgb(colors[2])
        a.imshow(rgb, interpolation="antialiased")
        a.set_title(f"{k['name']} ({k['px']:.2f} nm/px)", fontsize=11)
    for a in ax.ravel():
        a.set_axis_off()
    ax.ravel()[-1].legend(handles=[Patch(color=c, label=t) for c, t in zip(
        colors, ("annotated by expert", "prediction", "null lines, draw 1 of 10"))],
        loc="center", frameon=False, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- outcome
def record(path, T, A, D, N):
    c = json.load(open(path))
    t = T.set_index(["image", "source"])
    gap = {n: float(t.loc[(n, "annotated"), "readable_pct"] - t.loc[(n, "null_lines"), "readable_pct"])
           for n in T.image.unique()}
    a = A.set_index("image")
    c["results"] = {
        "filled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "G1": "PASS" if (T[T.source == "null_lines"].n_sampled > 0).all() else "FAIL",
        "G2_readable_gap_points": {k: round(v, 1) for k, v in gap.items()},
        "G2_discriminates": bool(all(v >= 20 for v in gap.values())),
        "G3_P3b_membrane_like_conclusion": "stands" if all(v >= 20 for v in gap.values()) else "WITHDRAWN",
        "G4_auc_template": a.auc_template.round(3).to_dict(),
        "G4_auc_separation": a.auc_separation.round(3).to_dict(),
        "G4_template_better_on_every_image": bool((a.auc_template > a.auc_separation).all()),
        "G5_share_of_extra_within_100nm_pct": D.set_index("image").pct_50_100nm.round(1).to_dict(),
        "null_placement": json.loads(N.round(1).to_json(orient="records"))}
    json.dump(c, open(path, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="one TRAIN image (smoke run)")
    ap.add_argument("--out", help="output directory (required with --only)")
    ap.add_argument("--draws", type=int, default=DRAWS)
    args = ap.parse_args()
    assert not args.only or args.out, "--only needs --out"
    out = Path(args.out) if args.out else DIAG
    out.mkdir(parents=True, exist_ok=True)
    crit = DIAG / "p3b2_criteria.json"
    assert json.load(open(crit))["written_before_running"], "criteria must exist first"
    images = [args.only] if args.only else C.TRAIN
    # a smoke run still needs the group mates for the leave-one-out template
    needed = sorted({m for n in images for m in GROUPS[group_of(n)]})
    log("start; args", sys.argv[1:], "seed", SEED, "images", images, "draws", args.draws)

    data, ann = {}, {}
    for n in needed:
        data[n] = load_image(n)
        ann[n] = sample(data[n], data[n]["mask"])
    stack05 = np.load(RES / "straightened_stack.npy").mean(0)       # TEM 05, secondary only
    half = 300.0
    t05 = np.interp(sep.GRID, np.linspace(-half, half, len(stack05)), stack05)

    prof_rows, table, aucs, dists, places, keeps = [], [], [], [], [], []
    for n in images:
        d = data[n]
        px = d["px"]
        others = [m for m in GROUPS[group_of(n)] if m != n]
        template = np.vstack([ann[m][1] for m in others]).mean(0)
        ref_sep = np.median([r["sep"] for m in others for r in ann[m][0] if r["readable"]])

        # per-pixel distance of the extra area
        e = d["dist"][d["extra"]]
        q = np.percentile(e, [10, 25, 50, 75, 90])
        row = dict(image=n, group_nm=group_of(n), extra_area_um2=len(e) * (px / 1000) ** 2,
                   p10_nm=q[0], p25_nm=q[1], median_nm=q[2], p75_nm=q[3], p90_nm=q[4])
        for lo, hi, lab in ((50, 100, "50_100nm"), (100, 200, "100_200nm"), (200, 500, "200_500nm"),
                            (500, 1000, "500_1000nm"), (1000, np.inf, "over_1000nm")):
            row[f"pct_{lab}"] = 100 * float(((e > lo) & (e <= hi)).mean())
        dists.append(row)

        iso, iso_p3b = isolated_masks(d)
        sets = {"annotated": [ann[n]], "isolated": [sample(d, iso)], "isolated_p3b": [sample(d, iso_p3b)],
                "null_lines": []}
        air = air_mask(d["img"], px)
        rbc = rbc_mask(d["img"], px)
        forbidden = ndi.distance_transform_edt(~(d["mask"] | d["pred"])) * px < CLEAR_NM
        segments, _ = trace_segments(skeletonize(d["mask"]))
        templates = [s for s in segments if len(s) > 2 * END_MARGIN_PX]
        rng = np.random.default_rng([SEED, C.TRAIN.index(n)])
        null0 = None
        for k in range(args.draws):
            m, info = null_mask(templates, forbidden, air, px, rng)
            assert not (m & (d["mask"] | d["pred"])).any()
            null0 = m if null0 is None else null0
            sets["null_lines"].append(sample(d, m))
            places.append(dict(image=n, draw=k, **info))

        parts = {}
        for source, samples in sets.items():
            frames = []
            for k, (rows, profs) in enumerate(samples):
                f = pd.DataFrame(rows, columns=["row", "col", "sep", "reason", "readable"])
                f["readable"] = f.readable.astype(bool)
                for col, h in WINDOWS.items():
                    f[col] = pearson(profs, template, h)
                f["r_tem05"] = pearson(profs, t05, 300)
                f["in_rbc"] = rbc[f.row.values.astype(int), f.col.values.astype(int)]
                f["image"], f["source"], f["draw"] = n, source, k
                frames.append(f)
            parts[source] = pd.concat(frames, ignore_index=True)
            prof_rows.append(parts[source])
            s = summarise(n, source, parts[source])
            if source == "null_lines":
                per = [100 * f.readable.mean() for f in frames if len(f)]
                s["readable_pct_min_draw"], s["readable_pct_max_draw"] = min(per), max(per)
            table.append(s)

        A, B = parts["annotated"], parts["null_lines"]
        sep_score = lambda f: np.where(f.readable, -np.abs(f.sep - ref_sep), -1e9)
        aucs.append(dict(image=n, group_nm=group_of(n), auc_template=auc(A.r.values, B.r.values),
                         auc_template150=auc(A.r150.values, B.r150.values),
                         auc_template_tem05=auc(A.r_tem05.values, B.r_tem05.values),
                         auc_separation=auc(sep_score(A), sep_score(B)),
                         auc_separation_readable_only=auc(sep_score(A[A.readable]), sep_score(B[B.readable])),
                         sep_reference_nm=ref_sep))
        keeps.append(dict(name=n, img=d["img"], mask=d["mask"], pred=d["pred"], px=px, null0=null0))
        got = {s["source"]: s["readable_pct"] for s in table if s["image"] == n}
        log(f"{n}: readable % " + ", ".join(f"{k} {v:.1f}" for k, v in got.items())
            + f"; AUC template {aucs[-1]['auc_template']:.3f} vs SEPARATION {aucs[-1]['auc_separation']:.3f}"
            + f"; extra within 100 nm {dists[-1]['pct_50_100nm']:.1f}%"
            + f"; null length placed {np.mean([p['length_placed_pct'] for p in places if p['image'] == n]):.0f}%")

    P = pd.concat(prof_rows, ignore_index=True)
    T, A, D, N = pd.DataFrame(table), pd.DataFrame(aucs), pd.DataFrame(dists), pd.DataFrame(places)
    T = T.merge(A.drop(columns="group_nm"), on="image", how="left")
    written = []
    for df, fn in ((T, "null_control.csv"), (P, "null_profiles.csv"), (D, "pixel_distance.csv"),
                   (N, "null_placement.csv")):
        df.to_csv(out / fn, index=False, float_format="%.5g")
        written.append(out / fn)
    if not args.only:
        figure(P, T, FIG)
        null_overlays(keeps, out / "null_overlays.png")
        record(crit, T, A, D, N)
        written += [FIG, out / "null_overlays.png", crit]
    log("end; files written:", ", ".join(str(f) for f in written))


if __name__ == "__main__":
    main()
