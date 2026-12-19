#!/usr/bin/env python3
"""Markdown tables from result CSVs.  Usage: python scripts/tables.py static <csv> | replay <csv>"""
import sys
import numpy as np, pandas as pd

kind, path = sys.argv[1], sys.argv[2]
d = pd.read_csv(path)


def md(df, floatfmt="{:.2f}"):
    df = df.reset_index()
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


if kind == "static":
    order = list(dict.fromkeys(d["mask"]))
    meths = list(dict.fromkeys(d["method"]))
    print(f"images: {d.image.nunique()}, masks: {len(order)}, measured pixels changed: {int(d.changed_observed.sum())}\n")

    # cases where a method reconstructs the gap exactly have MSE 0 and PSNR = inf in the organizer evaluator;
    # they are listed and left out of every mean, for all methods alike (paired comparison on the same cases)
    _p = d.pivot_table(index=["image", "mask"], columns="method", values="PSNR", aggfunc="first")
    _bad = _p[~np.isfinite(_p).all(axis=1)]
    if len(_bad):
        print(f"{len(_bad)} of {len(_p)} (image, mask) cases have an exact reconstruction (MSE 0, PSNR inf) by at least one method and are "
              "left out of all means below, for every method:\n\n" + md(_bad.reset_index().replace(np.inf, "inf (exact)"), "{:.2f}") + "\n")
        d = d[~pd.MultiIndex.from_frame(d[["image", "mask"]]).isin(_bad.index)]
    for metric, fmt in (("PSNR", "{:.2f}"), ("SSIM", "{:.4f}"), ("Pearson", "{:.4f}"), ("MSE", "{:.4g}"), ("gradient_Pearson", "{:.3f}"),
                        ("spectrum_error", "{:.4f}"), ("uncertainty_vs_error_Pearson", "{:.3f}"), ("coverage_90", "{:.3f}"), ("width_90", "{:.4f}"),
                        ("interval_score_90", "{:.4f}")):
        if metric not in d:
            continue
        p = d.pivot_table(index=["mask_family", "mask"], columns="method", values=metric)[meths]
        p = p.reindex(order, level=1)
        fam = d.pivot_table(index="mask_family", columns="method", values=metric)[meths]
        print(f"**{metric}** (mean over images, missing pixels)\n\n" + md(p, fmt) + "\n\nby mask family:\n\n" + md(fam, fmt) + "\n")
    g = d.pivot_table(index=["group", "mask_family"], columns="method", values="PSNR")[meths]
    print("**PSNR by acquisition and mask family**\n\n" + md(g) + "\n")
    c = d.pivot_table(index="group", columns="method", values=["coverage_90", "width_90", "uncertainty_vs_error_Pearson"])
    c.columns = [f"{a} {b}" for a, b in c.columns]
    print("**uncertainty by acquisition**\n\n" + md(c, "{:.3f}") + "\n")
else:
    d["cost"] = d.rows_measured / d.rows_total

    _inf = ~np.isfinite(d.PSNR)
    if _inf.any():
        print(f"{int(_inf.sum())} frame scores have MSE 0 (PSNR inf): " + ", ".join(f"{k[0]} / {k[1]} / {k[2]} x{v}" for k, v in d[_inf].groupby(["frame", "recon", "policy"]).size().items())
              + ". They are left out of the means of that setting only (an exact reconstruction would otherwise make the mean infinite).\n")
        d.loc[_inf, "PSNR"] = np.nan
    print(f"frames scored: {d.groupby(['recon','policy','fraction']).size().iloc[0]} per setting, sequences: {sorted(set(d.sequence))}, "
          f"measured pixels changed: {int(d.changed_observed.sum())}\n")
    print("Missing-pixel metrics are the organizer evaluator's numbers on the unscanned rows. Two schedules with the same row "
          "count leave different rows unscanned; the `full_` metrics are the evaluator's whole-frame numbers (same pixels for every schedule).\n")
    for metric, fmt in (("PSNR", "{:.2f}"), ("SSIM", "{:.4f}"), ("Pearson", "{:.4f}"), ("MSE", "{:.4g}"), ("gradient_Pearson", "{:.3f}"),
                        ("full_gradient_Pearson", "{:.3f}"), ("full_SSIM", "{:.4f}"), ("full_PSNR", "{:.2f}"),
                        ("spectrum_error", "{:.4f}"), ("uncertainty_vs_error_Pearson", "{:.3f}"), ("coverage_90", "{:.3f}"), ("width_90", "{:.4f}"),
                        ("interval_score_90", "{:.4f}")):
        if metric not in d:
            continue
        p = d.pivot_table(index=["recon", "policy"], columns="fraction", values=metric)
        print(f"**{metric}** (mean over frames; columns = fraction of lines measured)\n\n" + md(p, fmt) + "\n")
    print("**PSNR by acquisition sequence**\n\n" + md(d.pivot_table(index=["sequence", "recon", "policy"], columns="fraction", values="PSNR")) + "\n")
    print("**coverage_90 by acquisition sequence**\n\n" + md(d.pivot_table(index=["sequence", "recon", "policy"], columns="fraction", values="coverage_90"), "{:.3f}") + "\n")
    bs = d.groupby(["sequence", "recon", "policy", "fraction"]).PSNR.mean().unstack("policy")
    fixed_cols = [c for c in ("uniform", "uniform_ends", "interleaved", "random") if c in bs]
    best = bs[fixed_cols].max(axis=1)
    which = bs[fixed_cols].idxmax(axis=1)
    pf = d.pivot_table(index=["sequence", "recon", "fraction", "t"], columns="policy", values="PSNR")
    pf["bestfixed"] = pf[fixed_cols].max(axis=1)
    print("best fixed schedule per cell:\n\n" + md(which.unstack("fraction"), "{}") + "\n")
    for ad in ("adaptive", "adaptive_hedged"):
        if ad not in bs:
            continue
        delta = (bs[ad] - best).unstack("fraction")
        print(f"**{ad} minus best fixed schedule, dB PSNR, by sequence** (positive = {ad} wins; same reconstructor, same row count)\n\n" + md(delta) + "\n")
        if "uniform" in bs:
            print(f"**{ad} minus uniform schedule, dB PSNR, by sequence**\n\n" + md((bs[ad] - bs["uniform"]).unstack("fraction")) + "\n")
            # per-frame risk against the uniform schedule on the same frames (frame 0 is identical by construction)
            q = pf[pf.index.get_level_values("t") > 0]
            dd = q[ad] - q["uniform"]
            risk = dd.groupby(level=[0, 1]).agg(frames="size", mean="mean", lose_gt_1dB=lambda v: float((v < -1).mean()),
                                                p05=lambda v: float(v.quantile(0.05)), worst="min")
            print(f"**per-frame {ad} minus uniform, all budgets pooled** (lose_gt_1dB = share of frames losing more than 1 dB)\n\n" + md(risk, "{:.3f}") + "\n")
        wr = (pf[ad] > pf["bestfixed"]).groupby(level=[0, 1, 2]).mean().unstack("fraction")
        print(f"**share of frames where {ad} beats every fixed schedule on that frame**\n\n" + md(wr) + "\n")
        if "full_gradient_Pearson" in d:
            g = d.groupby(["sequence", "recon", "policy", "fraction"]).full_gradient_Pearson.mean().unstack("policy")
            print(f"**{ad} minus best fixed, whole-frame gradient Pearson (texture), by sequence**\n\n"
                  + md((g[ad] - g[fixed_cols].max(axis=1)).unstack("fraction"), "{:.3f}") + "\n")
        ms = d.groupby(["sequence", "recon", "policy", "fraction"]).MSE.mean().unstack("policy")
        print(f"**mean squared error ratio, best fixed / {ad}** (above 1 = {ad} has less error; mean of MSE over frames, not of PSNR)\n\n"
              + md((ms[fixed_cols].min(axis=1) / ms[ad]).unstack("fraction")) + "\n")
    for o, label in (("oracle", "non-causal oracle rows (chosen with the true current frame) minus best fixed: ceiling"),
                     ("oracle_lag1", "oracle rows of the true previous frame minus best fixed")):
        if o in bs:
            print(f"**{label}, dB**\n\n" + md((bs[o] - best).unstack("fraction").dropna()) + "\n")
            if "adaptive" in bs:
                print(f"**adaptive minus {o}, dB**\n\n" + md((bs["adaptive"] - bs[o]).unstack("fraction").dropna()) + "\n")
