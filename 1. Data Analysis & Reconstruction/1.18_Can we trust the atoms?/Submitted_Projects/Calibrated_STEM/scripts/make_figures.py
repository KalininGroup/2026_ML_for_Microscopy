"""Publication figures from outputs/scores/*/report.json and prediction CSVs."""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from trustatoms.data import PREPARED, ROOT, load_split
from trustatoms.viz import METHOD_COLOR, METHOD_LABEL, NEUTRAL, SERIES, TEXT2, style

import matplotlib.pyplot as plt  # noqa: E402

FIG = ROOT / "figures"


def report(ds):
    return json.loads((ROOT / "outputs" / "scores" / ds / "report.json").read_text())


def fig_enhancers(ds="ladder-all-test"):
    """Same fixed finder F* on raw vs enhanced images: F1 and matched error per noise level."""
    r = report(ds)
    order = ["starter-gaussian", "fstar", "enh-gaussian", "enh-median", "enh-tv", "enh-wavelet", "enh-nlm",
             "enh-bm3d", "enh-unet_denoise", "enh-nlm_sigma1", "enh-wavelet_sigma1", "heatmap", "fused"]
    order = [m for m in order if m in r]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    # (a) dot chart overall F1 with group-bootstrap CI
    ax = axes[0]
    y = np.arange(len(order))[::-1]
    for yi, m in zip(y, order):
        f = r[m]["all_images"]["f1"]
        lo, hi = r[m]["bootstrap"]["f1_ci"]
        c = METHOD_COLOR.get(m, SERIES[0] if m.startswith("enh-") and "sigma1" not in m else NEUTRAL)
        if "sigma1" in m:
            c = SERIES[7]
        ax.plot([lo, hi], [yi, yi], color=c, lw=2)
        ax.plot(f, yi, "o", color=c, ms=6)
        ax.text(0.712, yi, f"{f:.3f}", va="center", fontsize=7, color=TEXT2)
    ax.set_yticks(y, [METHOD_LABEL.get(m, m).replace("_sigma1", " (σ=1, misspecified)") for m in order], fontsize=8)
    ax.set_xlim(0.7, 1.0)
    ax.set_xlabel("Detection F1 (pooled, 95 % scene-bootstrap CI)")
    ax.set_title("(a) Full-coverage detection, synthetic test")
    # (b,c) per noise level for key methods
    key = [m for m in ["starter-gaussian", "fstar", "enh-nlm", "enh-unet_denoise", "enh-nlm_sigma1", "heatmap", "fused"] if m in r]
    cols = {"starter-gaussian": NEUTRAL, "fstar": SERIES[0], "enh-nlm": SERIES[3], "enh-unet_denoise": SERIES[4],
            "enh-nlm_sigma1": SERIES[7], "heatmap": SERIES[1], "fused": SERIES[2]}
    for ax, k, lab in [(axes[1], "f1", "Detection F1"), (axes[2], "mean_error_px", "Mean matched error (px)")]:
        for m in key:
            pn = r[m]["per_noise"]
            lv = sorted(pn)
            ax.plot([int(v[-2:]) for v in lv], [pn[v][k] for v in lv], "-o", ms=3, color=cols[m],
                    label=METHOD_LABEL.get(m, m).replace("_sigma1", " (σ=1)"))
        ax.set_xlabel("Noise level (ladder index, 0 = cleanest)")
        ax.set_ylabel(lab)
    axes[1].set_title("(b) Detection vs noise")
    axes[2].set_title("(c) Localisation vs noise (matched only)")
    axes[1].set_ylim(0.0, 1.01)
    axes[2].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_enhancers_synthetic.png")
    plt.close(fig)


def fig_selective(dss=("ladder-all-test", "experimental-test")):
    methods = ["starter-gaussian", "fstar", "heatmap", "fused"]
    fig, axes = plt.subplots(len(dss), 3, figsize=(12, 3.6 * len(dss)), squeeze=False)
    for row, ds in zip(axes, dss):
        r = report(ds)
        for m in methods:
            if m not in r:
                continue
            s = r[m]["selective_fine"]
            cov = [p["coverage"] for p in s]
            kw = dict(color=METHOD_COLOR[m], label=METHOD_LABEL[m], ms=3)
            row[0].plot(cov, [p["accepted_failure_rate"] for p in s], "-o", **kw)
            row[1].plot(cov, [p["f1"] for p in s], "-o", **kw)
            row[2].plot(cov, [p["mean_error_px"] for p in s], "-o", **kw)
        name = "synthetic test" if "ladder" in ds else "experimental (10 images)"
        row[0].set(ylabel="Accepted failure rate (F1 < 0.8)", xlabel="Retained image coverage", title=f"Failures vs coverage — {name}")
        row[1].set(ylabel="Pooled F1 of retained images", xlabel="Retained image coverage", title=f"F1 vs coverage — {name}")
        row[2].set(ylabel="Mean matched error (px)", xlabel="Retained image coverage", title=f"Error vs coverage — {name}")
        row[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_selective.png")
    plt.close(fig)


def fig_audit(ds="ladder-all-test"):
    r = report(ds)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    # (a) invented-column detection AUROC per enhancer, agnostic model
    ms = [m for m in r if "audit" in r[m] and "invented_auroc" in r[m]["audit"] and m != "fused" and not m.endswith("-tb")]
    ms = sorted(ms, key=lambda m: r[m]["audit"]["invented_auroc"])
    y = np.arange(len(ms))
    ax = axes[0]
    for yi, m in zip(y, ms):
        a = r[m]["audit"]
        c = SERIES[4] if "unet" in m or m == "heatmap" else (SERIES[7] if "sigma1" in m else SERIES[0])
        ax.plot(a["invented_auroc"], yi, "o", color=c, ms=6)
        ax.text(0.951, yi + 0.28, f"{a['invented_auroc']:.3f}  (n FP = {a['n_false_positive']})", va="center", fontsize=6.5, color=TEXT2)
    ax.set_yticks(y, [METHOD_LABEL.get(m, m).replace("_sigma1", " (σ=1)") for m in ms], fontsize=8)
    ax.set_xlim(0.95, 1.0)
    ax.set_xlabel("AUROC: raw-evidence trust flags invented columns")
    ax.set_title("(a) Detecting columns the enhancer invented\n(pink = learned, unseen by the trust model)")
    # (b) reliability of column probability (fused)
    ax = axes[1]
    for m, c in [("fused", SERIES[2]), ("fstar", SERIES[0])]:
        if m in r and "reliability" in r[m].get("audit", {}):
            rel = np.array(r[m]["audit"]["reliability"])
            rel = rel[rel[:, 2] >= 20]  # drop bins with < 20 columns
            ax.plot(rel[:, 0], rel[:, 1], "-o", color=c, label=METHOD_LABEL[m])
    ax.plot([0, 1], [0, 1], "--", color=NEUTRAL, lw=1)
    ax.set(xlabel="Predicted P(true column)", ylabel="Observed fraction matched", title="(b) Column-level calibration (test; bins n ≥ 20)")
    ax.legend(fontsize=7)
    # (c) sigma coverage
    ax = axes[2]
    for m, c in [("fused", SERIES[2]), ("fstar", SERIES[0]), ("heatmap", SERIES[1])]:
        if m in r and "sigma_coverage" in r[m].get("audit", {}):
            cv = r[m]["audit"]["sigma_coverage"]
            q = sorted(float(k) for k in cv)
            ax.plot(q, [cv[str(k)] for k in q], "-o", color=c, label=METHOD_LABEL[m])
    ax.plot([0.45, 1], [0.45, 1], "--", color=NEUTRAL, lw=1)
    ax.set(xlabel="Nominal coverage of predicted σ circle", ylabel="Observed coverage", title="(c) Positional uncertainty coverage (test)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_audit.png")
    plt.close(fig)


def read_pred(path):
    d = defaultdict(list)
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["x"] != "":
                d[r["image_id"]].append(r)
    return d


def fig_overlay(ds_name="experimental", split="test", image_ids=None, tag="experimental"):
    """Raw / enhanced / references / predictions / unreliable regions for selected images."""
    from trustatoms import pipeline

    pipeline.load_state()
    data = {r["image_id"]: (r, im, xy) for r, im, xy in load_split(ds_name, split)}
    ids = image_ids or sorted(data)[:2]
    fig, axes = plt.subplots(len(ids), 4, figsize=(15, 4.7 * len(ids)), squeeze=False)
    from atoms_challenge.metrics import match_coordinates

    for row, iid in zip(axes, ids):
        r, im, ref = data[iid]
        res = pipeline.run_method("fused", im)
        den = pipeline.enhance("unet_denoise", im)
        t = res["table"]
        xy = res["xy"]
        pairs, _ = match_coordinates(xy, ref, 2.0)
        tp = np.zeros(len(xy), bool)
        tp[pairs[:, 0]] = True
        fn = np.setdiff1d(np.arange(len(ref)), pairs[:, 1])
        row[0].imshow(im, cmap="gray")
        row[0].set_title(f"Raw\n{iid.replace('particlelocseg-', '')}")
        row[1].imshow(den, cmap="gray")
        row[1].set_title("U-Net denoised\n(visual reference only)")
        row[2].imshow(im, cmap="gray")
        row[2].scatter(ref[:, 0], ref[:, 1], s=50, facecolors="none", edgecolors=SERIES[3], lw=0.9, label="reference")
        row[2].scatter(xy[tp, 0], xy[tp, 1], s=9, c=SERIES[2], label="prediction, matched")
        row[2].scatter(xy[~tp, 0], xy[~tp, 1], s=22, marker="x", c=SERIES[7], label="prediction, unmatched (FP)")
        row[2].scatter(ref[fn, 0], ref[fn, 1], s=60, marker="s", facecolors="none", edgecolors=SERIES[4], lw=1.1, label="missed reference (FN)")
        m = res["metrics"] if "metrics" in res else None
        f1 = 2 * tp.sum() / max(2 * tp.sum() + (~tp).sum() + len(fn), 1)
        row[2].set_title(f"Trust-fused vs reference\nF1 = {f1:.3f}, image confidence = {res['image_confidence']:.2f}")
        # unreliable regions: raw-data residual chi map + flags
        chi = t["evidence"]["chi_map"]
        row[3].imshow(im, cmap="gray")
        hm = row[3].imshow(np.log10(np.maximum(chi, 1e-3)), cmap="magma", alpha=0.55, vmin=-0.5, vmax=1.5)
        unsup = res["unsupported"]
        row[3].scatter(xy[~unsup, 0], xy[~unsup, 1], s=8, c=SERIES[2], label="supported by raw data")
        if unsup.any():
            row[3].scatter(xy[unsup, 0], xy[unsup, 1], s=40, marker="^", c=SERIES[3], label="unsupported (invented?)")
        if len(res["erased_xy"]):
            row[3].scatter(res["erased_xy"][:, 0], res["erased_xy"][:, 1], s=50, marker="D", facecolors="none",
                           edgecolors=SERIES[0], lw=1.2, label="raw-supported, not reported (erased?)")
        sig = res["sigma"]
        row[3].set_title(f"Trust map: log10 local χ² (raw residual)\nmedian positional σ = {np.median(sig):.2f} px")
        plt.colorbar(hm, ax=row[3], fraction=0.046, pad=0.02)
        for a in row:
            a.set_axis_off()
        row[2].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2)
        row[3].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=1)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_overlay_{tag}.png")
    plt.close(fig)


def fig_erasure(ds_name="experimental", split="test", image_id=None, enhancers=("nlm_sigma1", "tv"), tag="experimental"):
    """Columns erased by an enhancer, recovered as 'raw-supported but not reported' flags."""
    from atoms_challenge.metrics import match_coordinates

    from trustatoms import pipeline

    pipeline.load_state()
    data = {r["image_id"]: (r, im, xy) for r, im, xy in load_split(ds_name, split)}
    iid = image_id or sorted(data)[0]
    r, im, ref = data[iid]
    fig, axes = plt.subplots(1, 1 + len(enhancers), figsize=(5 * (1 + len(enhancers)), 5.2))
    axes[0].imshow(im, cmap="gray")
    axes[0].scatter(ref[:, 0], ref[:, 1], s=40, facecolors="none", edgecolors=SERIES[3], lw=0.8, label="reference")
    axes[0].set_title(f"Raw + reference\n{iid.replace('particlelocseg-', '')}")
    axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.01))
    for ax, e in zip(axes[1:], enhancers):
        res = pipeline.run_method("enh-" + e, im)
        ax.imshow(res["enhanced"], cmap="gray")
        xy = res["xy"]
        ex = res["erased_xy"]
        ax.scatter(xy[:, 0], xy[:, 1], s=9, c=SERIES[2], label=f"F* on enhanced ({len(xy)})")
        if len(ex):
            pe, _ = match_coordinates(ex, ref, 2.0)
            ok = np.zeros(len(ex), bool)
            ok[pe[:, 0]] = True
            ax.scatter(ex[ok, 0], ex[ok, 1], s=55, marker="D", facecolors="none", edgecolors=SERIES[0], lw=1.3,
                       label=f"flagged erased, is a reference column ({ok.sum()})")
            ax.scatter(ex[~ok, 0], ex[~ok, 1], s=55, marker="D", facecolors="none", edgecolors=SERIES[7], lw=1.3,
                       label=f"flagged erased, no reference ({(~ok).sum()})")
        lab = METHOD_LABEL.get("enh-" + e, "F* + " + e).replace("_sigma1", " (σ=1, misspecified)")
        ax.set_title(f"{lab}\nimage confidence {res['image_confidence']:.2f}")
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=1)
    for a in axes:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(FIG / f"fig_erasure_{tag}.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="enhancers,selective,audit,overlay")
    ap.add_argument("--overlay-ids", default=None)
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    style()
    w = args.which.split(",")
    if "enhancers" in w:
        fig_enhancers()
    if "selective" in w:
        fig_selective()
    if "audit" in w:
        fig_audit()
    if "erasure" in w:
        fig_erasure(image_id=args.overlay_ids.split(",")[0] if args.overlay_ids else None)
    if "overlay" in w:
        fig_overlay(image_ids=args.overlay_ids.split(",") if args.overlay_ids else None)


if __name__ == "__main__":
    main()
