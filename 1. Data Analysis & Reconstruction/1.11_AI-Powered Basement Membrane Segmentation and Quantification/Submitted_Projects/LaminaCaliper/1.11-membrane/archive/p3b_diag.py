"""P3b: what is the extra predicted area on TRAIN - fringe around annotated membrane, or isolated?

  python p3b_diag.py                      # all 5 TRAIN images, baseline and TTA maps, figure 13
  python p3b_diag.py --only "TEM 38" --out DIR   # quick check, writes only to DIR, no figure

Criteria and definitions: results/p3b_diag/p3b_criteria.json (written before the first run).
SEPARATION = separation.analyse_arrays, rule b, native pixels. TEST images are never loaded.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.transform import resize

import detector_v5_rf as C
import separation as sep

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results" / "p3_v6"
DIAG = ROOT / "results" / "p3b_diag"
FIG = ROOT / "results" / "figures_final" / "13_diagnosis.png"
SEED = 0
THR = 0.9
DILATE_NM = 50
FRINGE_NM = 100
MIN_LEN_NM = 500
MATCH_NM = 20
FIG_IMAGE = "TEM 17"
VARIANTS = {"plain": "oof_plain", "tta": "oof_tta"}
S8 = np.ones((3, 3))


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "[P3B]", *a, flush=True)


def separation_points(name, img, mask, px):
    """Rule b along the skeleton of mask (same protocol for annotated and isolated)."""
    if not mask.any():
        return []
    sep.RULE = "b"
    return sep.analyse_arrays(name, img, mask, px)[0]


def stats(rows):
    s = np.array([r["sep"] for r in rows if r["readable"]])
    if not len(s):
        return dict(median=np.nan, q25=np.nan, q75=np.nan, n_readable=0, n_points=len(rows))
    q25, med, q75 = np.percentile(s, [25, 50, 75])
    return dict(median=med, q25=q25, q75=q75, n_readable=len(s), n_points=len(rows))


def verdict(pct_iso, pct_fringe, diff):
    if pct_fringe > 50:
        return "OVER-THICK"
    if pct_iso > 50 and np.isfinite(diff) and abs(diff) <= MATCH_NM:
        return "INCOMPLETE"
    return "UNDECIDED"


def one_image(name, stem, ann_cache):
    assert name in C.TRAIN, f"{name} is not a TRAIN image"
    img, mask, px = C.load_native(name)
    img5, mask5, px5 = C.to5(img, mask, px)
    prob = np.load(P3 / f"{stem}_{name.replace(' ', '_')}.npy")
    assert prob.shape == mask5.shape, (prob.shape, mask5.shape)
    pred5 = C.clean(prob >= THR, px5)
    ratio5 = float(pred5.sum() / mask5.sum())
    pred = resize(pred5.astype(float), img.shape, order=0, anti_aliasing=False) > 0.5

    dist = ndi.distance_transform_edt(~mask) * px          # nm to the expert mask
    extra = pred & (dist > DILATE_NM)
    lab, n = ndi.label(extra, structure=S8)
    ids = np.arange(1, n + 1)
    area_px = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    mind = np.asarray(ndi.minimum(dist, lab, ids))
    length = np.asarray(ndi.sum(skeletonize(extra), lab, ids)) * px
    is_fr = mind <= FRINGE_NM
    fringe = np.r_[False, is_fr][lab]
    iso = np.r_[False, ~is_fr][lab]
    iso_long = np.r_[False, ~is_fr & (length > MIN_LEN_NM)][lab]

    if name not in ann_cache:
        ann_cache[name] = separation_points(name, img, mask, px)
    ann_rows = ann_cache[name]
    iso_rows = separation_points(name, img, iso_long, px)
    a, b = stats(ann_rows), stats(iso_rows)

    um2 = (px / 1000) ** 2
    ex = extra.sum()
    pct_fr = 100 * fringe.sum() / ex
    pct_iso = 100 * iso.sum() / ex
    diff = b["median"] - a["median"]
    far = extra & (dist > FRINGE_NM)
    row = dict(
        image=name, px_nm_native=round(px, 3),
        mask_area_um2=mask.sum() * um2, pred_area_um2=pred.sum() * um2, area_ratio_5p51grid=ratio5,
        extra_area_um2=ex * um2, fringe_area_um2=fringe.sum() * um2, isolated_area_um2=iso.sum() * um2,
        pct_fringe=pct_fr, pct_isolated=pct_iso,
        n_fringe_components=int(is_fr.sum()), n_isolated_components=int((~is_fr).sum()),
        n_isolated_gt500nm=int((~is_fr & (length > MIN_LEN_NM)).sum()),
        sep_isolated_median=b["median"], sep_isolated_q25=b["q25"], sep_isolated_q75=b["q75"],
        sep_isolated_n_readable=b["n_readable"], sep_isolated_n_points=b["n_points"],
        sep_annotated_median=a["median"], sep_annotated_q25=a["q25"], sep_annotated_q75=a["q75"],
        sep_annotated_n_readable=a["n_readable"], sep_annotated_n_points=a["n_points"],
        sep_diff_nm=diff,
        pct_extra_50_100nm=100 - 100 * far.sum() / ex, pct_extra_gt100nm=100 * far.sum() / ex,
        pct_fringe_area_gt100nm=100 * (far & fringe).sum() / max(fringe.sum(), 1),
        mask_area_frac=mask.mean(), pred_area_frac=pred.mean(), implied_area_frac=(mask | iso).mean(),
        mask_width_median_nm=float(np.median([r["mask_width_nm"] for r in ann_rows])),
        mask_width_area_over_skeleton_nm=float(mask.sum() / skeletonize(mask).sum() * px),
        verdict=verdict(pct_iso, pct_fr, diff))
    pts = [dict(image=name, px_nm_native=round(px, 3), source=src, row=r["row"], col=r["col"],
                sep=r["sep"], readable=r["readable"], reason=r["reason"])
           for src, rows in (("annotated", ann_rows), ("isolated", iso_rows)) for r in rows]
    log(f"{stem} {name}: extra {row['extra_area_um2']:.2f} um2, fringe {pct_fr:.1f}% / isolated {pct_iso:.1f}%, "
        f"SEP iso {b['median']:.1f} vs ann {a['median']:.1f}, {row['verdict']}")
    keep = dict(img=img, mask=mask, px=px, fringe=fringe, iso=iso, ann=ann_rows, isorows=iso_rows, row=row)
    return row, pts, keep


def group_table(D, P):
    out = []
    for g, f in (("3.38", D.px_nm_native < 4.5), ("5.51", D.px_nm_native > 4.5)):
        d = D[f]
        if not len(d):
            continue
        ex = d.extra_area_um2.sum()
        r = dict(group_nm=g, images=" ".join(d.image), extra_area_um2=ex,
                 pct_fringe=100 * d.fringe_area_um2.sum() / ex, pct_isolated=100 * d.isolated_area_um2.sum() / ex,
                 implied_area_frac_median=d.implied_area_frac.median(), mask_area_frac_median=d.mask_area_frac.median())
        for src in ("isolated", "annotated"):
            s = P[(P.source == src) & P.image.isin(d.image) & P.readable].sep
            r.update({f"sep_{src}_median": s.median(), f"sep_{src}_q25": s.quantile(0.25),
                      f"sep_{src}_q75": s.quantile(0.75), f"sep_{src}_n_readable": len(s)})
        out.append(r)
    return pd.DataFrame(out)


def figure(k, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    blue, orange, aqua, ink, grey = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
    img, mask, px, row = k["img"], k["mask"], k["px"], k["row"]
    rgb = np.repeat(np.clip(img / 255, 0, 1)[..., None], 3, axis=2)
    for m, c in ((k["fringe"], orange), (k["iso"], aqua), (mask, blue)):
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(to_rgb(c))

    fig = plt.figure(figsize=(15, 6.6), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1, 1], left=0.01, right=0.99, top=0.84, bottom=0.11, wspace=0.16)
    ax = fig.add_subplot(gs[0])
    ax.imshow(rgb, interpolation="antialiased")
    L = 1000 / px
    H, W = img.shape
    ax.plot([W - 80 - L, W - 80], [H - 80, H - 80], color="white", lw=4)
    ax.text(W - 80 - L / 2, H - 115, "1 µm", color="white", ha="center", fontsize=9)
    ax.set_axis_off()
    ax.set_title(f"A  {row['image']} ({px:.2f} nm/px)", loc="left", color=ink, fontsize=11)
    ax.legend(handles=[Patch(color=blue, label="annotated by expert"),
                       Patch(color=orange, label=f"fringe: {row['pct_fringe']:.0f}% of extra"),
                       Patch(color=aqua, label=f"isolated: {row['pct_isolated']:.0f}% of extra")],
              loc="upper center", bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False, fontsize=9)

    bins = np.arange(20, 301, 10)
    hists = []
    for rows, c, lab in ((k["ann"], blue, "B  along annotated membrane"), (k["isorows"], aqua, "C  along isolated prediction")):
        s = np.array([r["sep"] for r in rows if r["readable"]])
        w = np.full(len(s), 100 / len(s)) if len(s) else None
        hists.append((s, w, c, lab))
    top = max([np.histogram(s, bins, weights=w)[0].max() for s, w, _, _ in hists if len(s)] or [1]) * 1.18
    for i, (s, w, c, lab) in enumerate(hists):
        a = fig.add_subplot(gs[i + 1])
        a.set_title(lab, loc="left", color=ink, fontsize=11)
        if len(s):
            a.hist(s, bins, weights=w, color=c, edgecolor="white", linewidth=1)
            med = np.median(s)
            a.axvline(med, color=ink, ls="--", lw=1)
            a.text(med + 5, top * 0.93, f"median {med:.0f} nm\nn = {len(s)}", color=ink, fontsize=9, va="top")
        else:
            a.text(0.5, 0.5, "no readable points", transform=a.transAxes, ha="center", color=grey)
        a.set_xlim(20, 300)
        a.set_ylim(0, top)
        a.set_xlabel("distance between the two dark lines, nm", color=ink, fontsize=9)
        if i == 0:
            a.set_ylabel("% of readable points per 10 nm", color=ink, fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(colors=grey, labelsize=8)
    fig.suptitle(f"Predicted area the expert did not mark, {row['image']} (a TRAIN image, prediction from a model "
                 "that did not see it)", x=0.01, ha="left", color=ink, fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def record_results(path, D, G):
    """Add the outcome to the criteria file; the pre-run fields stay as written."""
    c = json.load(open(path))
    cols = ["image", "px_nm_native", "pct_fringe", "pct_isolated", "sep_isolated_median",
            "sep_isolated_q25", "sep_isolated_q75", "sep_annotated_median", "sep_diff_nm",
            "implied_area_frac", "mask_area_frac", "verdict"]
    c["results"] = {
        "filled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "G1": "PASS" if len(D) == len(C.TRAIN) and D.pct_fringe.notna().all() else "FAIL",
        "G2": "PASS" if D.sep_isolated_median.notna().all() and len(G) == 2 else "FAIL",
        "G3_per_image": dict(zip(D.image, D.verdict)),
        "G4_implied_area_frac": dict(zip(D.image, D.implied_area_frac.round(4))),
        "per_image": json.loads(D[cols].round(4).to_json(orient="records")),
        "per_group": json.loads(G.round(4).to_json(orient="records"))}
    json.dump(c, open(path, "w"), indent=1)


def overlays(keeps, path):
    """All TRAIN images with the three classes, for a by-eye check of what the labels sit on."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    colors = ("#f47230", "#00b894", "#257de0")
    fig, ax = plt.subplots(2, 3, figsize=(18, 12), facecolor="white")
    for a, k in zip(ax.ravel(), keeps):
        img, row = k["img"], k["row"]
        rgb = np.repeat(np.clip(img / 255, 0, 1)[..., None], 3, axis=2)
        for m, c in zip((k["fringe"], k["iso"], k["mask"]), colors):
            rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(to_rgb(c))
        a.imshow(rgb, interpolation="antialiased")
        a.set_title(f"{row['image']} ({k['px']:.2f} nm/px): fringe {row['pct_fringe']:.0f}%, "
                    f"isolated {row['pct_isolated']:.0f}% of extra", fontsize=11)
    for a in ax.ravel():
        a.set_axis_off()
    ax.ravel()[-1].legend(handles=[Patch(color=c, label=t) for c, t in zip(
        (colors[2], colors[0], colors[1]), ("annotated by expert", "extra: fringe", "extra: isolated"))],
        loc="center", frameon=False, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="one TRAIN image, e.g. 'TEM 38'")
    ap.add_argument("--out", help="output directory (required with --only)")
    args = ap.parse_args()
    assert not args.only or args.out, "--only needs --out"
    out = Path(args.out) if args.out else DIAG
    out.mkdir(parents=True, exist_ok=True)
    crit_path = DIAG / "p3b_criteria.json"
    assert json.load(open(crit_path))["written_before_running"], "criteria must exist first"
    np.random.seed(SEED)
    images = [args.only] if args.only else C.TRAIN
    log("start; args", sys.argv[1:], "seed", SEED, "images", images, "thr", THR)
    ann_cache, written, keeps, tables = {}, [], [], {}
    for variant, stem in VARIANTS.items():
        rows, pts = [], []
        for name in images:
            r, p, k = one_image(name, stem, ann_cache)
            rows.append(r)
            pts += p
            if variant == "plain":
                keeps.append(k)
        D, P = pd.DataFrame(rows), pd.DataFrame(pts)
        G = group_table(D, P)
        suf = "" if variant == "plain" else "_tta"
        for df, fn in ((D, f"diag{suf}.csv"), (G, f"diag_groups{suf}.csv"), (P, f"sep_points{suf}.csv")):
            df.to_csv(out / fn, index=False, float_format="%.5g")
            written.append(out / fn)
        tables[variant] = (D, G)
    if not args.only:
        figure(next(k for k in keeps if k["row"]["image"] == FIG_IMAGE), FIG)
        overlays(keeps, out / "overlays_all5.png")
        written += [FIG, out / "overlays_all5.png"]
        record_results(crit_path, *tables["plain"])
        written.append(crit_path)
    log("end; files written:", ", ".join(str(f) for f in written))


if __name__ == "__main__":
    main()
