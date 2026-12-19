"""Stage 2 of the nanometre check: a hybrid line. The detector says WHICH structure is the membrane,
the training-free ridge filter of P3g says WHERE its two dark lines are.

At every position of the detector's smoothed centreline B, the nearest ridge line on each side is
looked up along the ruler's own normal; the hybrid line H runs through the midpoints of those pairs
and has a gap where there is no pair. H is then measured exactly like B in Stage 1.
Nothing is trained or fitted: the ridge lines are P3g's stored leave-one-out predictions.
Criteria (written before the first run): results/nm_check/criteria_nm.json.

  python hybrid_v1.py --smoke    (after nm_check_v1.py --smoke)
  python hybrid_v1.py            (after nm_check_v1.py)
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import nm_check_v1 as S1
from nm_check_v1 import (COL, GATE_NM, GATE_PCT, GROUP, MAIN, MATCH_NM, OUT, ROOT, SEED, STEP_NM, TRAIN,
                         log, med)

WINDOW_NM = 100.0                    # search +-100 nm along the normal
INNER_NM = 10.0                      # the ruler's own inner search limit
HALF_STRIP_NM = 3.9                  # half a diagonal of one 5.51 nm grid pixel
CROP_NM = 2000.0
CROP_IMAGE = "17"                    # the project's pre-chosen map image


def ridge_points(n):
    """(x, y) in native pixels of P3g's held-out ridge lines of image n (stored on the 5.51 nm grid)."""
    pred = np.load(ROOT / "results" / "p3g" / "p3g_predictions.npz")[n]
    return S1.native_xy(np.argwhere(pred), pred.shape, S1.image(n)[0].shape)


def bracket(B, ridges, px):
    """For every position of B: the nearest ridge offset on each side along the normal (nm),
    the midpoint of the pair (native x, y) and whether a pair exists."""
    n_pos = len(B["used"])
    t_left, t_right = np.full(n_pos, np.nan), np.full(n_pos, np.nan)
    mid = np.full((n_pos, 2), np.nan)
    if n_pos and len(ridges):
        R = ridges * px
        tree = cKDTree(R)
        reach = np.hypot(WINDOW_NM, HALF_STRIP_NM)
        for k, (p, nrm) in enumerate(zip(B["xy"] * px, B["normal"])):
            near = tree.query_ball_point(p, reach)
            if not near:
                continue
            d = R[near] - p
            t = d @ nrm
            u = d @ np.array([-nrm[1], nrm[0]])
            t = t[(np.abs(u) <= HALF_STRIP_NM) & (np.abs(t) >= INNER_NM) & (np.abs(t) <= WINDOW_NM)]
            left, right = t[t < 0], t[t > 0]
            if len(left):
                t_left[k] = left.max()
            if len(right):
                t_right[k] = right.min()
            if len(left) and len(right):
                mid[k] = (p + (left.max() + right.min()) / 2 * nrm) / px
    has = np.isfinite(mid[:, 0])
    return t_left, t_right, mid, has


def hybrid_lines(B, mid, has):
    """Runs of consecutive B positions that have a pair -> polylines through their midpoints.
    Runs shorter than 40 native px are dropped, as for the other two lines.
    Returns (polylines, share of B positions that survive)."""
    runs, cur = [], []
    for k in range(len(has)):
        joined = (cur and B["line"][k] == B["line"][cur[-1]]
                  and B["pos_um"][k] - B["pos_um"][cur[-1]] <= STEP_NM / 1000 + 1e-6)
        if has[k] and (not cur or joined):
            cur.append(k)
            continue
        if cur:
            runs.append(cur)
        cur = [k] if has[k] else []
    if cur:
        runs.append(cur)
    kept = [(r, mid[r]) for r in runs if len(r) > 1]
    kept = [(r, p) for r, p in kept if S1.long_enough([p])]
    n_kept = sum(len(r) for r, _ in kept)
    return [p for _, p in kept], (n_kept / len(has) if len(has) else np.nan)


def build(n, B, ridges):
    """Hybrid of one line B: raw midpoints, the 200 nm version and their measurements."""
    px = S1.image(n)[2]
    t_left, t_right, mid, has = bracket(B, ridges, px)
    raw_lines, share_kept = hybrid_lines(B, mid, has)
    lines = S1.hand_like(raw_lines, px)
    return dict(lines=lines, raw_lines=raw_lines, mid=mid, has=has, width=t_right - t_left,
                share_pair=float(has.mean()) if len(has) else np.nan, share_kept=share_kept)


def at_b(B, H, px):
    """Index into H of the position nearest to every B position, -1 if none within MATCH_NM."""
    j = np.full(len(B["used"]), -1)
    if len(H["used"]) and len(j):
        d, k = cKDTree(H["xy"] * px).query(B["xy"] * px)
        j[d <= MATCH_NM] = k[d <= MATCH_NM]
    return j


def random_hybrid(args):
    n, k, geo = args
    h = build(n, geo, ridge_points(n))
    H = S1.measure(n, h["lines"])
    return k, S1.own_median(H), len(H["used"]), int(H["used"].sum()), h["share_pair"]


def unpack(z, prefix):
    return {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}


def run_image(n, pool, smoke, cache):
    img, mask, px = S1.image(n)
    z = np.load(cache / f"lines_{n}.npz")
    A, B, Braw = unpack(z, "A_"), unpack(z, "B_"), unpack(z, "raw_")
    h = build(n, B, ridge_points(n))
    H = S1.measure(n, h["lines"])
    Hraw = S1.measure(n, h["raw_lines"])
    cH, cHraw = S1.compare(H, A, px), S1.compare(Hraw, A, px)

    # one row per matched B-A pair, H looked up at the B position
    i, j, d = S1.match(B, A, px)
    k = at_b(B, H, px)[i]
    has_h = k >= 0
    pairs = pd.DataFrame(dict(
        image=f"TEM {n}", px_nm=round(px, 4), arc_um_B=B["pos_um"][i], arc_um_A=A["pos_um"][j],
        match_dist_nm=d, sep_A=A["sep"][j], sep_B=B["sep"][i], sep_H=np.nan,
        used_A=A["used"][j], used_B=B["used"][i], used_H=False,
        has_pair=h["has"][i], has_H=has_h, ridge_pair_width_nm=h["width"][i]))
    pairs.loc[has_h, "sep_H"] = H["sep"][k[has_h]]
    pairs.loc[has_h, "used_H"] = H["used"][k[has_h]]
    pairs["diff_B_A"] = pairs.sep_B - pairs.sep_A
    pairs["diff_H_A"] = pairs.sep_H - pairs.sep_A
    pairs["in_common"] = pairs.used_A & pairs.used_B & pairs.used_H

    # G14: H and B on the SAME positions
    c = pairs[pairs.in_common]
    gap_b, gap_h = abs(med(c.sep_B) - med(c.sep_A)), abs(med(c.sep_H) - med(c.sep_A))
    abs_b, abs_h = med(np.abs(c.diff_B_A)), med(np.abs(c.diff_H_A))
    row = dict(
        image=f"TEM {n}", share_B_with_pair_pct=100 * h["share_pair"],
        share_B_in_H_pct=100 * h["share_kept"], traced_um_H=S1.length_um(h["lines"], px),
        **{f"H_{key}": val for key, val in cH.items() if key not in ("median_L", "own_median_L")},
        median_H=cH["median_L"], own_median_H=cH["own_median_L"],
        rawH_median=cHraw["median_L"], rawH_gap=cHraw["gap"], rawH_med_abs_paired=cHraw["med_abs_paired"],
        rawH_matched_um=cHraw["matched_um"],
        common_n=len(c), common_um=len(c) * STEP_NM / 1000, common_median_A=med(c.sep_A),
        common_median_B=med(c.sep_B), common_median_H=med(c.sep_H), common_gap_B=gap_b, common_gap_H=gap_h,
        common_med_abs_B=abs_b, common_med_abs_H=abs_h,
        H_beats_B=bool(len(c) and gap_h < gap_b and abs_h < abs_b),
        median_ridge_pair_width_nm=med(h["width"][h["has"]]),
        ruler_minus_pair_width_abs_med_nm=med(np.abs(pairs.sep_H - pairs.ridge_pair_width_nm).dropna()))
    log(f"TEM {n}: pair at {row['share_B_with_pair_pct']:.0f}% of B, {row['share_B_in_H_pct']:.0f}% kept in H "
        f"({row['traced_um_H']:.2f} um); common {row['common_um']:.2f} um: A {row['common_median_A']:.1f}, "
        f"B {row['common_median_B']:.1f}, H {row['common_median_H']:.1f}; gap B {gap_b:.1f} H {gap_h:.1f}; "
        f"|paired| B {abs_b:.1f} H {abs_h:.1f}; H beats B {row['H_beats_B']}")

    # control: the same construction on the random lines
    rz = np.load(cache / f"random_{n}.npz")
    draws = sorted({int(key.split("_")[0]) for key in rz.files})
    res = pool.map(random_hybrid, [(n, k, unpack(rz, f"{k}_")) for k in draws], chunksize=1)
    rnd = pd.DataFrame(res, columns=["draw", "median_sep", "n_positions", "n_used", "share_pair"])
    rnd.insert(0, "image", f"TEM {n}")
    rnd["median_A_matched"] = cH["median_A"]
    rnd["gap"] = (rnd.median_sep - cH["median_A"]).abs()
    g = rnd.gap.dropna()
    p10, p50, p90 = np.percentile(g, [GATE_PCT, 50, 90]) if len(g) else (np.nan,) * 3
    row.update(randomH_n=len(g), randomH_gap_p10=p10, randomH_gap_p50=p50, randomH_gap_p90=p90,
               randomH_median_p50=float(rnd.median_sep.median()),
               randomH_share_with_pair_pct=100 * float(rnd.share_pair.mean()),
               randomH_positions_median=float(rnd.n_positions.median()))
    log(f"    hybrid of random lines: pair at {row['randomH_share_with_pair_pct']:.0f}% of them, gap "
        f"p10/p50/p90 {p10:.1f}/{p50:.1f}/{p90:.1f} nm, median SEPARATION {row['randomH_median_p50']:.1f} nm")
    return row, pairs, rnd, h


# ------------------------------------------------------------------ figure 26
def crop_window(mask_xy, px, shape):
    """2 um square of CROP_IMAGE holding the most matched B positions (chosen without looking at H)."""
    half = CROP_NM / 2 / px
    tree = cKDTree(mask_xy)
    count = [len(tree.query_ball_point(p, half, p=np.inf)) for p in mask_xy]
    c = mask_xy[int(np.argmax(count))]
    c = np.clip(c, half, np.array([shape[1], shape[0]]) - half)
    return c[0] - half, c[0] + half, c[1] - half, c[1] + half


def figure26(S, pairs, rnd1, rnd2, extra, cache, path):
    images = [n for n in TRAIN if f"TEM {n}" in set(S.image)]
    fig = plt.figure(figsize=(16, 9.5), facecolor=COL["bg"])
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[1.15, 1], hspace=0.34, wspace=0.12)
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    for x, n in enumerate(images):
        r = S[S.image == f"TEM {n}"].iloc[0]
        for off, data, colour in ((-0.18, rnd1[(rnd1.image == f"TEM {n}") & (rnd1.source == MAIN)], COL["R"]),
                                  (0.18, rnd2[rnd2.image == f"TEM {n}"], COL["H"])):
            meds = data.median_sep.dropna()
            if len(meds) > 1:
                body = a.violinplot(meds, [x + off], widths=0.34, showextrema=False)["bodies"][0]
                body.set_facecolor(colour); body.set_alpha(0.3); body.set_edgecolor("none")
        if r.common_n:
            a.fill_between([x - 0.32, x + 0.32], r.common_median_A - GATE_NM, r.common_median_A + GATE_NM,
                           color=COL["A"], alpha=0.18, lw=0)
            for off, key, marker, colour in ((-0.2, "common_median_A", "o", COL["A"]),
                                             (0.0, "common_median_B", "D", COL["B"]),
                                             (0.2, "common_median_H", "s", COL["H"])):
                a.plot(x + off, r[key], marker, ms=8, color=colour, mec=COL["bg"], mew=1.3)
        a.annotate(f"{r.common_um:.1f} µm", (x, 0.02), xycoords=("data", "axes fraction"), ha="center",
                   fontsize=8, color=COL["muted"])
        d = pairs[(pairs.image == f"TEM {n}") & pairs.in_common]
        rng = np.random.default_rng(SEED)
        for off, key, colour in ((-0.2, "diff_B_A", COL["B"]), (0.2, "diff_H_A", COL["H"])):
            v = d[key].to_numpy()
            if len(v):
                b.plot(x + off + rng.uniform(-0.12, 0.12, len(v)), v, ".", ms=3, color=colour, alpha=0.35)
                q = np.percentile(v, [25, 50, 75])
                b.vlines(x + off, q[0], q[2], color=COL["ink"], lw=2)
                b.plot(x + off, q[1], "o", ms=5, color=COL["ink"])
    handles = [plt.Line2D([], [], marker="o", ls="", color=COL["A"], ms=8, label="expert"),
               plt.Line2D([], [], marker="D", ls="", color=COL["B"], ms=8, label="detector"),
               plt.Line2D([], [], marker="s", ls="", color=COL["H"], ms=8, label="hybrid"),
               plt.Rectangle((0, 0), 1, 1, color=COL["R"], alpha=0.3, label="random lines"),
               plt.Rectangle((0, 0), 1, 1, color=COL["H"], alpha=0.3, label="hybrid of random lines (almost none can be built)")]
    a.legend(handles=handles, frameon=False, fontsize=8, ncol=5, loc="upper center")
    lo, hi = a.get_ylim()
    a.set_ylim(lo - 0.12 * (hi - lo), hi + 0.14 * (hi - lo))
    a.set_ylabel("median SEPARATION (nm)")
    a.set_title("A. Same places for all three lines (µm = how much membrane that is)", loc="left")
    b.axhspan(-GATE_NM, GATE_NM, color=COL["A"], alpha=0.18, lw=0)
    b.axhline(0, color=COL["ink"], lw=0.8)
    b.set_ylabel("line minus expert, place by place (nm)")
    b.set_title("B. The same places one by one (blue: detector, green: hybrid)", loc="left")
    for ax in (a, b):
        S1.style(ax); S1.x_labels(ax, images); ax.set_xlim(-0.6, len(images) - 0.4)

    img, mask, px = S1.image(CROP_IMAGE)
    z = np.load(cache / f"lines_{CROP_IMAGE}.npz")
    A, B = unpack(z, "A_"), unpack(z, "B_")
    i, _, _ = S1.match(B, A, px)
    x0, x1, y0, y1 = crop_window(B["xy"][i] if len(i) else B["xy"], px, img.shape)
    c.imshow(img, cmap="gray", interpolation="antialiased")
    h = extra[CROP_IMAGE]
    a_lines = S1.expert_lines(CROP_IMAGE)
    b_lines = S1.hand_like(S1.detector_lines(MAIN, CROP_IMAGE)[0], px)
    for lines, colour, label, lw in ((a_lines, COL["A"], "expert", 2), (b_lines, COL["B"], "detector", 2),
                                     (h["lines"], "#35c435", "hybrid", 2.4)):
        for k, p in enumerate(lines):
            c.plot(p[:, 0], p[:, 1], color=colour, lw=lw, label=label if k == 0 else None)
    r = ridge_points(CROP_IMAGE)
    c.plot(r[:, 0], r[:, 1], ".", ms=1.6, color="#ffe000", label="ridge filter's dark lines")
    c.set_xlim(x0, x1); c.set_ylim(y1, y0); c.set_axis_off()
    c.plot([x0 + 0.06 * (x1 - x0), x0 + 0.06 * (x1 - x0) + 500 / px], [y1 - 0.05 * (y1 - y0)] * 2,
           color="white", lw=4)
    c.text(x0 + 0.06 * (x1 - x0), y1 - 0.075 * (y1 - y0), "500 nm", color="white", fontsize=9)
    c.legend(loc="upper right", fontsize=8, markerscale=3)
    c.set_title(f"C. TEM {CROP_IMAGE}: the three lines on the tissue", loc="left")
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
    t0 = time.time()
    log("start hybrid_v1", "args", sys.argv[1:], "seed", SEED, "output", out)
    rows, pairs, rnds, extra = [], [], [], {}
    with Pool(S1.WORKERS) as pool:
        for n in ((CROP_IMAGE,) if args.smoke else TRAIN):
            row, p, rnd, h = run_image(n, pool, args.smoke, cache)
            rows.append(row); pairs.append(p); rnds.append(rnd); extra[n] = h
    H = pd.DataFrame(rows)
    P = pd.concat(pairs, ignore_index=True)
    RH = pd.concat(rnds, ignore_index=True)
    stage1 = pd.read_csv(out / "stage1_summary.csv")
    r1 = pd.read_csv(out / "random_medians.csv")
    summary = stage1[stage1.source == MAIN].drop(columns="source").merge(H, on="image")
    # stage 1 calls the line it compares "L"; in this table it is B (H columns start with H_)
    summary = summary.rename(columns={"median_A": "median_A_on_B_stretches", "rej_A_pct": "rej_A_pct_on_B_stretches",
                                      "H_median_A": "median_A_on_H_stretches",
                                      "H_rej_L_pct": "rej_H_pct", "H_rej_A_pct": "rej_A_pct_on_H_stretches"})
    summary.columns = [c.replace("_of_L", "_of_line").replace("_L_", "_B_") if not c.startswith("H_")
                       else c.replace("_of_L", "_of_line").replace("_L_", "_") for c in summary.columns]
    summary.columns = [c[:-2] + "_B" if c.endswith("_L") and not c.startswith("H_") else c for c in summary.columns]
    P.to_csv(out / "nm_by_position.csv", index=False, float_format="%.3f")
    summary.to_csv(out / "nm_summary.csv", index=False, float_format="%.4f")
    RH.to_csv(out / "random_hybrid_medians.csv", index=False, float_format="%.4f")
    wins = int(H.H_beats_B.sum())
    G = dict(G14=dict(passed=bool(wins >= 3), images_where_H_beats_B=wins,
                      per_image={r["image"]: dict(H_beats_B=r["H_beats_B"], common_positions=r["common_n"],
                                                  gap_B_nm=r["common_gap_B"], gap_H_nm=r["common_gap_H"],
                                                  med_abs_B_nm=r["common_med_abs_B"],
                                                  med_abs_H_nm=r["common_med_abs_H"]) for r in rows}))
    (out / "gates_stage2.json").write_text(json.dumps(G, indent=1))
    figure26(summary, P, r1, RH, extra, cache, out / "figure26_hybrid.png")
    log("G14", G["G14"]["passed"], f"(H beats B on {wins} images)")
    log(f"end hybrid_v1, {time.time() - t0:.0f} s; files in {out}: nm_by_position.csv, nm_summary.csv, "
        "random_hybrid_medians.csv, gates_stage2.json, figure26_hybrid.png")


if __name__ == "__main__":
    main()
