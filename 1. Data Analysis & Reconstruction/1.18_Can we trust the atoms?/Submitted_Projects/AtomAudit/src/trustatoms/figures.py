"""Figures for the notebook/report, built only from evaluate.py outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atoms_challenge.data import read_manifest, read_sample

from . import core

COL = {
    "raw": "#444444",
    "gauss0.5": "#9ecae1",
    "gauss1": "#3182bd",
    "gauss2": "#08519c",
    "median3": "#31a354",
    "tv": "#e6550d",
    "wavelet": "#756bb1",
    "nlm": "#d6616b",
    "bilateral": "#bcbd22",
    "bm3d": "#17becf",
}


def noise_curves(rep, path):
    per = pd.read_csv(rep / "synthetic_test_per_noise.csv")
    exp = pd.read_csv(rep / "experimental_full_coverage.csv").set_index("method")
    per["lvl"] = per.noise_level.str[-2:].astype(int)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for m, g in per.groupby("method"):
        lw = 2.4 if m in ("raw", "gauss1") else 1.2
        ax[0].plot(g.lvl, g.f1, "-o", ms=3, lw=lw, color=COL[m], label=m)
        ax[1].plot(g.lvl, g.mean_err_px, "-o", ms=3, lw=lw, color=COL[m])
    ax[0].set(xlabel="synthetic noise level (0 = cleanest)", ylabel="pooled F1", title="Synthetic test: detection")
    ax[1].set(xlabel="synthetic noise level", ylabel="mean matched error (px)", title="Synthetic test: position error")
    ax[0].legend(fontsize=7, ncol=2)
    order = exp.sort_values("f1").index
    ax[2].barh(range(len(order)), exp.loc[order, "f1"], color=[COL[m] for m in order])
    ax[2].errorbar(
        exp.loc[order, "f1"],
        range(len(order)),
        xerr=[exp.loc[order, "f1"] - exp.loc[order, "f1_lo"], exp.loc[order, "f1_hi"] - exp.loc[order, "f1"]],
        fmt="none",
        color="k",
        lw=0.8,
    )
    ax[2].set_yticks(range(len(order)), order)
    ax[2].set_xlim(0.85, 0.96)
    ax[2].axvline(exp.loc["raw", "f1"], color="k", ls=":", lw=1)
    ax[2].set(xlabel="pooled F1 (95% CI, image bootstrap)", title="Experimental (10 images): every enhancer ≤ raw")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def spacing(rep, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for a, name in zip(ax, ["synthetic_test", "experimental"]):
        r = pd.read_csv(rep / f"{name}_recall_by_spacing.csv", index_col=0)
        x = np.arange(len(r))
        for m in ["raw", "gauss0.5", "gauss1", "gauss2", "median3", "tv"]:
            a.plot(x, r[m], "-o", color=COL[m], lw=2.2 if m in ("raw", "gauss1") else 1.2, label=m)
        a.set_xticks(x, [f"{i}\nn={n}" for i, n in zip(r.index, r.n_reference)], fontsize=7)
        a.set(xlabel="true nearest-neighbour spacing (px)", ylabel="recall", title=name.replace("_", " "), ylim=(0, 1.02))
    ax[0].legend(fontsize=7)
    fig.suptitle("Where enhancement erases columns: tightly spaced columns are lost first")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def selective(rep, path, methods=("raw", "gauss1", "gauss2", "tv")):
    s = pd.read_csv(rep / "synthetic_test_selective.csv")
    cc = pd.read_csv(rep / "synthetic_test_column_coverage.csv")
    ce = pd.read_csv(rep / "experimental_column_coverage.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for m in methods:
        for conf, ls in [("est_f1", "-"), ("starter_conf", ":")]:
            g = s[(s.method == m) & (s.confidence == conf)]
            ax[0].plot(g.coverage, g.accepted_failure_rate, ls, color=COL[m], label=f"{m} {'est. F1' if conf == 'est_f1' else 'starter'}")
            g2 = cc[(cc.method == m) & (cc.score == ("p_true" if conf == "est_f1" else "conf_starter"))]
            ax[1].plot(g2.coverage, g2.false_rate, ls, color=COL[m])
            g3 = ce[(ce.method == m) & (ce.score == ("p_true" if conf == "est_f1" else "conf_starter"))]
            ax[2].plot(g3.coverage, g3.false_rate, ls, color=COL[m])
    ax[0].set(xlabel="accepted image coverage", ylabel="accepted images with F1 < 0.8", title="Synthetic test: image-level (solid = ours)")
    ax[1].set(xlabel="retained column coverage", ylabel="fraction of retained columns that are false", title="Synthetic test: column-level")
    ax[2].set(xlabel="retained column coverage", ylabel="fraction false", title="Experimental: column-level (mostly frame-edge columns)")
    ax[0].legend(fontsize=6, ncol=2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def calibration(rep, path, methods=("raw", "gauss1", "gauss2", "tv")):
    e = pd.read_parquet(rep / "synthetic_test_images_scored.parquet")
    x = pd.read_parquet(rep / "experimental_images_scored.parquet")
    fig, ax = plt.subplots(1, len(methods), figsize=(4 * len(methods), 3.8), constrained_layout=True)
    for a, m in zip(ax, methods):
        g = e[e.method == m]
        a.scatter(g.est_f1, g.f1, s=3, alpha=0.25, color=COL[m], label="synthetic test")
        h = x[x.method == m]
        a.scatter(h.est_f1, h.f1, s=30, marker="*", color="red", label="experimental")
        a.plot([0, 1], [0, 1], "k:", lw=1)
        a.axhline(0.8, color="grey", lw=0.6)
        a.set(xlim=(0.2, 1.01), ylim=(0.2, 1.01), xlabel="estimated F1 (from the image only)", ylabel="true F1", title=m)
    ax[0].legend(fontsize=7)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def overlay(rep, exp_data, syn_data, path, exp_id=None, syn_id=None):
    """Original vs enhanced, references, predictions, unreliable columns and
    audit flags for one experimental and one synthetic high-noise image."""
    cols_e = pd.read_parquet(rep / "experimental_columns_scored.parquet")
    aud_e = pd.read_parquet(rep / "experimental_audit_scored.parquet")
    cols_s = pd.read_parquet(rep / "synthetic_test_columns_scored.parquet")
    aud_s = pd.read_parquet(rep / "synthetic_test_audit_scored.parquet")
    img_s = pd.read_parquet(rep / "synthetic_test_images_scored.parquet")
    img_e = pd.read_parquet(rep / "experimental_images_scored.parquet")
    if exp_id is None:  # the experimental image where gauss1 loses most columns
        exp_id = img_e[img_e.method == "gauss1"].sort_values("fn").image_id.iloc[-1]
    if syn_id is None:  # a high-noise synthetic image where raw fails and gauss1 does not
        cand = img_s[(img_s.noise_level == "noise-10")].pivot(index="image_id", columns="method", values="f1")
        syn_id = (cand["gauss1"] - cand["raw"]).sort_values().index[-1]
    rows = []
    for data, iid, cols, aud, tag in [
        (exp_data, exp_id, cols_e, aud_e, "experimental"),
        (syn_data, syn_id, cols_s, aud_s, "synthetic"),
    ]:
        row = next(r for r in read_manifest(data) if r["image_id"] == iid)
        image, ref = read_sample(data, row)
        rows.append((tag, iid, core.scale(image), ref, cols[cols.image_id == iid], aud[aud.image_id == iid]))
    fig, ax = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    for r, (tag, iid, s, ref, cols, aud) in enumerate(rows):
        for c, m in enumerate(["raw", "gauss1"]):
            a = ax[r, c]
            a.imshow(core.enhance(m, s), cmap="gray")
            a.scatter(*ref.T, s=70, facecolors="none", edgecolors="lime", lw=0.9, label="reference")
            p = cols[cols.method == m]
            sc = a.scatter(p.x, p.y, c=p.p_true, cmap="RdYlBu", vmin=0, vmax=1, s=16, edgecolors="k", lw=0.3, label="detection (colour = trust ranking score)")
            f = aud[(aud.method == m) & aud.flag]
            a.scatter(f.x, f.y, marker="x", s=60, color="magenta", lw=1.6, label="audit: review candidate (possible missed column)")
            h, w = s.shape
            a.add_patch(plt.Rectangle((1.5, 1.5), w - 4, h - 4, fill=False, ec="yellow", ls="--", lw=0.8))
            tp, fp = int(p.tp.sum()), int((~p.tp).sum())
            a.set_title(f"{tag} | {m}: {tp} matched, {fp} extra, {len(ref) - tp} missed", fontsize=9)
            a.set_axis_off()
            if r == 0 and c == 0:
                a.legend(loc="upper left", fontsize=7, framealpha=0.85)
        # enhancement-induced displacement field among matched columns
        a = ax[r, 2]
        a.imshow(s, cmap="gray", alpha=0.6)
        pr = cols[cols.method == "raw"][["x", "y"]].to_numpy()
        pg = cols[cols.method == "gauss1"]
        if len(pr) and len(pg):
            d, j = core.cKDTree(pr).query(pg[["x", "y"]].to_numpy())
            ok = d <= 2
            v = pg[["x", "y"]].to_numpy()[ok] - pr[j[ok]]
            q = a.quiver(pr[j[ok], 0], pr[j[ok], 1], 8 * v[:, 0], 8 * v[:, 1], np.hypot(*v.T), cmap="viridis", angles="xy", scale_units="xy", scale=1, width=0.004, clim=(0, 1))
            a.text(2, 6, f"median shift {np.median(np.hypot(*v.T)):.2f} px", color="w", fontsize=8)
        a.set_title(f"{tag}: column shift raw→gauss1 (arrows ×8)", fontsize=9)
        a.set_axis_off()
    fig.colorbar(sc, ax=ax[:, 1], shrink=0.5, label="reference-trained trust ranking score")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return exp_id, syn_id


def all_figures(rep, exp_data, syn_data, out):
    rep, out = Path(rep), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    noise_curves(rep, out / "fig1_enhancement_effect.png")
    spacing(rep, out / "fig2_erasure_by_spacing.png")
    selective(rep, out / "fig3_error_vs_coverage.png")
    calibration(rep, out / "fig4_estimated_vs_true_f1.png")
    ids = overlay(rep, exp_data, syn_data, out / "fig5_failure_overlay.png")
    import json

    gate = json.loads((rep / "summary.json").read_text()).get("noise_gate_sigma")
    sweep_root = rep.parent / "sweep"
    if gate and (sweep_root / "wei/images.parquet").exists():
        noise_gate(rep, sweep_root, out / "fig6_noise_gate.png", gate)
    return ids


def noise_gate(rep, sweep_root, path, gate):
    """Per-image F1(gauss1) - F1(raw) against the measured white-noise sigma,
    for each domain, with the gate fitted on synthetic validation."""
    sweep_root = Path(sweep_root)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    for name, d, col, mk, s in [
        ("synthetic test", "ladder-test", "#bbbbbb", ".", 4),
        ("Wei experimental", "wei", "#e6550d", "o", 22),
        ("ParticleLocSeg experimental", "experimental", "#3182bd", "*", 90),
    ]:
        im = pd.read_parquet(sweep_root / d / "images.parquet", columns=["image_id", "method", "f1", "white_sigma"])
        p = im.pivot(index="image_id", columns="method", values="f1")
        sig = im[im.method == "raw"].set_index("image_id").white_sigma
        ax.scatter(sig, p.gauss1 - p.raw, s=s, marker=mk, color=col, alpha=0.35 if d == "ladder-test" else 0.85, label=name, edgecolors="none" if mk != "*" else "k", lw=0.4)
    ax.axhline(0, color="k", lw=0.7)
    ax.axvline(gate, color="k", ls="--", lw=1)
    ax.text(gate * 1.1, -0.33, f"gate σ* = {gate:.3f}\n(fitted on synthetic validation)", fontsize=8)
    ax.set_xscale("log")
    ax.set(xlabel="measured white-noise σ of the raw image (scaled units)", ylabel="F1(Gaussian σ=1) − F1(raw), per image", ylim=(-0.4, 0.8), xlim=(3e-4, 1), title="Smoothing helps only above a noise level learned from synthetic data")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(path, dpi=150)
    plt.close(fig)
