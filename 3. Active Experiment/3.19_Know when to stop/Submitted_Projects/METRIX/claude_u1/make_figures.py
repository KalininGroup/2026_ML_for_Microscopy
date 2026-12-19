"""Publication figures for METRIX (Challenge 3.19, "Know when to stop").

Reads only frozen results (results/v1_outer, claude_u1/results) and the processed
starter data; recomputes per-view Otsu masks with the frozen fold models via
workbench.engine_adapter.ObservationEngine (fit_final_v1 cache).  Writes PNGs to
claude_u1/figures/.  Run:  C:\\Python314\\python.exe claude_u1\\make_figures.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))
from workbench.engine_adapter import ObservationEngine, resolve_paths  # noqa: E402
from reliable_sem.v1 import view_cost  # noqa: E402

DATA = Path("G:/michack3-work/data/processed")
V1 = REPO / "results" / "v1_outer"
U1 = REPO / "claude_u1" / "results"
OUT = REPO / "claude_u1" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
TOL = 5.0
DPI = 300

sys.path.insert(0, "G:/michack-figures/shared")
from figure_style import apply_publication_style, style_axis  # noqa: E402

apply_publication_style(base_size=20, panel_label_size=30, legend_size=18)
matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Times New Roman:bold",
                            "mathtext.it": "Times New Roman:bold", "mathtext.bf": "Times New Roman:bold",
                            "mathtext.sf": "Times New Roman:bold", "mathtext.default": "regular"})
FS_PANEL, FS_AX, FS_TICK, FS_LEG, FS_ANN = 30, 26, 20, 18, 18
DLOW, DHIGH, TAU = r"$D_{\mathrm{low}}$", r"$D_{\mathrm{high}}$", r"$\tau$"


def pct(f, d=1):
    return f"{100 * f:.{d}f} %"
SPEC_COL = {"AsCast": "#0072B2", "Q980_0h_WC": "#D55E00", "Q980_9h_AC": "#009E73"}
SPEC_MK = {"AsCast": "o", "Q980_0h_WC": "s", "Q980_9h_AC": "^"}
C_OK, C_WS, C_AB = "#009E73", "#D55E00", "white"
FP_C, FN_C, TP_C = "#D55E00", "#0072B2", "#E6E6E6"
SPECIMENS = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]


def short(roi, spec):
    return roi[len(spec) + 1:]


SP_AB = {"AsCast": "Cast", "Q980_0h_WC": "0h", "Q980_9h_AC": "9h"}


def code(roi, spec):
    a, b = short(roi, spec).split("_")
    return f"{SP_AB[spec]}-{a[0]}{b[0]}"


def load_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# ------------------------------------------------------------------ data
rows = load_csv(V1 / "rows.csv")
by = {}
for r in rows:
    by.setdefault(r["policy"], {})[r["roi"]] = r
ADA = by["METRIX_adaptive"]
psum = {r["policy"]: r for r in load_csv(V1 / "policies_summary.csv")}
rnd = load_csv(V1 / "random_rows.csv")
u1cmp = {r["policy"]: r for r in load_csv(U1 / "u1_comparison.csv")}
u1tr = load_csv(U1 / "u1_decision_traces.csv")
U1T5 = {r["roi"]: r for r in u1tr if r["method"] == "METRIX-U1" and abs(fnum(r["tau_pp"]) - 5.0) < 1e-9}
index = json.loads((DATA / "index.json").read_text())
REG = {r["roi"]: r for r in index["regions"]}
ROIS = [r["roi"] for r in index["regions"]]
ROIS = sorted(ROIS, key=lambda x: (SPECIMENS.index(REG[x]["specimen"]), x))

MASK_CACHE = OUT / ".mask_cache.npz"
eng = None
if not MASK_CACHE.exists():
    eng = ObservationEngine(resolve_paths(data_dir=str(DATA), results_dir=str(REPO / "results")))
    assert eng.load_error is None, eng.load_error


def raw(roi, view):
    return np.load(DATA / "images" / f"{roi}__{view}.npy")


def disp(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def label(roi):
    return np.load(DATA / "labels" / f"{roi}.npy").astype(bool)


MASK = {}
if eng is None:
    _z = np.load(MASK_CACHE)
    for roi in ROIS:
        for v in ("bse_low", "se_low", "bse_high"):
            MASK[(roi, v)] = np.unpackbits(_z[f"{roi}__{v}"])[: 1024 * 1024].reshape(1024, 1024).astype(bool)
else:
    for roi in ROIS:
        for v in ("bse_low", "se_low", "bse_high"):
            MASK[(roi, v)] = np.asarray(eng._get_mask(roi, v)).astype(bool)
    np.savez_compressed(MASK_CACHE, **{f"{k[0]}__{k[1]}": np.packbits(m) for k, m in MASK.items()})
LAB = {roi: label(roi) for roi in ROIS}


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


# ---- verification vs rows.csv
diffs = {"low_pred": [], "se_raw": [], "high_pred": [], "reference_fraction": [], "iou_fixed_low": []}
for roi in ROIS:
    r = ADA[roi]
    diffs["low_pred"].append(abs(MASK[(roi, "bse_low")].mean() - fnum(r["low_pred"])))
    diffs["se_raw"].append(abs(MASK[(roi, "se_low")].mean() - fnum(r["se_raw"])))
    diffs["high_pred"].append(abs(MASK[(roi, "bse_high")].mean() - fnum(r["high_pred"])))
    diffs["reference_fraction"].append(abs(LAB[roi].mean() - fnum(r["reference_fraction"])))
    diffs["iou_fixed_low"].append(abs(iou(MASK[(roi, "bse_low")], LAB[roi]) - fnum(by["METRIX_fixed_low"][roi]["iou"])))
VER = {k: float(max(v)) for k, v in diffs.items()}
if eng is not None:
    VER["engine_row_verification"] = {k: v for k, v in eng.verification.items() if k != "mismatches"}
    (OUT / "verification.json").write_text(json.dumps(VER, indent=2))
print("verification max abs diff:", {k: v for k, v in VER.items() if k != "engine_row_verification"})


def overlay(img, mask, col=(1.0, 0.85, 0.0), alpha=0.45):
    rgb = np.dstack([img] * 3)
    c = np.array(col)[None, None, :]
    return np.where(mask[..., None], (1 - alpha) * rgb + alpha * c, rgb)


def errmap(pred, ref):
    m = np.zeros(pred.shape, np.uint8)
    m[pred & ref] = 1
    m[pred & ~ref] = 2
    m[~pred & ref] = 3
    return m


ERR_CMAP = ListedColormap(["black", TP_C, FP_C, FN_C])


def noax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def ds(a, k=1):
    return a[::k, ::k]


def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=DPI, bbox_inches="tight", pad_inches=0.08, facecolor="white", edgecolor="white")
    fig.savefig(p.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight", pad_inches=0.08, facecolor="white", edgecolor="white")
    plt.close(fig)
    print("wrote", p)


def plab(ax, letter, x=-0.02, y=1.02, ha="right"):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha=ha, va="bottom", fontsize=FS_PANEL,
            fontweight="bold", clip_on=False, zorder=20)


def rowid(ax, letter, sp, roi, x=-0.04):
    """Panel label + horizontal specimen/ROI identifier in a left text column."""
    ax.text(x, 1.0, f"({letter})", transform=ax.transAxes, ha="right", va="top", fontsize=FS_PANEL,
            fontweight="bold", clip_on=False, zorder=20)
    ax.text(x, 0.80, sp + "\n" + short(roi, sp).replace("_", "\n"), transform=ax.transAxes, ha="right", va="top",
            fontsize=FS_TICK, color=SPEC_COL[sp], linespacing=1.3, clip_on=False)


def sty(ax):
    style_axis(ax, tick_size=FS_TICK, label_size=FS_AX)


def cost(roi, v):
    return view_cost(REG[roi], v)


# ================================================================== Fig 1
def fig1():
    sel = ["AsCast_Detail_Nital", "Q980_0h_WC_Overview_Nital", "Q980_9h_AC_Detail_Vilella"]
    views = [("se_low", "SE-low"), ("se_high", "SE-high*"), ("bse_low", "BSE-low"), ("bse_high", "BSE-high")]
    fig, axs = plt.subplots(3, 5, figsize=(24, 16.5), gridspec_kw=dict(wspace=0.06, hspace=0.30))
    for i, roi in enumerate(sel):
        sp = REG[roi]["specimen"]
        for j, (v, nm) in enumerate(views):
            ax = axs[i, j]
            ax.imshow(disp(raw(roi, v)), cmap="gray", interpolation="antialiased")
            noax(ax)
            dw = REG[roi]["views"][v]["dwell_s"] * 1e6
            ax.set_xlabel(f"{dw:g} µs | cost {cost(roi, v)/1e6:.2f}×10⁶", fontsize=FS_ANN, labelpad=4)
            if i == 0:
                ax.set_title(nm, fontsize=FS_AX, pad=8)
        ax = axs[i, 4]
        ax.imshow(LAB[roi], cmap="gray", interpolation="nearest"); noax(ax)
        ax.set_xlabel(f"Reference {pct(LAB[roi].mean())}", fontsize=FS_ANN, labelpad=4)
        if i == 0:
            ax.set_title("Reference", fontsize=FS_AX, pad=8)
        rowid(axs[i, 0], "ABC"[i], sp, roi)
    save(fig, "fig1_modalities.png")


# ================================================================== Fig 2
def fig2():
    sel = ["AsCast_Detail_Vilella", "Q980_0h_WC_Overview_Nital", "Q980_9h_AC_Overview_Vilella"]
    fig = plt.figure(figsize=(25, 18))
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 0.78], wspace=0.06, hspace=0.25)
    heads = ["BSE-low", "BSE-low mask", "Reference", "FP / FN map", ""]
    for i, roi in enumerate(sel):
        sp = REG[roi]["specimen"]; r = ADA[roi]
        img = disp(raw(roi, "bse_low")); m = MASK[(roi, "bse_low")]; ref = LAB[roi]
        pf, rf = m.mean(), ref.mean()
        axs = [fig.add_subplot(gs[i, j]) for j in range(5)]
        axs[0].imshow(img, cmap="gray")
        axs[1].imshow(overlay(img, m))
        axs[2].imshow(ref, cmap="gray", interpolation="nearest")
        axs[3].imshow(errmap(m, ref), cmap=ERR_CMAP, vmin=0, vmax=3, interpolation="nearest")
        for a in axs:
            noax(a)
        xl = [f"{REG[roi]['views']['bse_low']['dwell_s']*1e6:g} µs dwell", f"Mask {pct(pf)}", f"Reference {pct(rf)}",
              f"|Mask − ref.| {abs(pf-rf)*100:.1f} pp | IoU {iou(m, ref):.2f}"]
        for a, t in zip(axs[:4], xl):
            a.set_xlabel(t, fontsize=FS_ANN, labelpad=4)
        if i == 0:
            for a, h in zip(axs, heads):
                a.set_title(h, fontsize=FS_AX, pad=8)
        rowid(axs[0], "ABC"[i], sp, roi)
        axs[4].text(0.04, 0.5,
                    f"Mask (BSE-low): {pct(pf)}\n  |Error| {abs(pf-rf)*100:.1f} pp\nFused BSE+SE: {pct(fnum(r['prediction_fraction']))}\n"
                    f"  |Error| {fnum(r['error_pp']):.1f} pp\nReference: {pct(rf)}\n"
                    f"Decision: {'ACCEPT' if r['accepted']=='True' else 'ABSTAIN'}",
                    transform=axs[4].transAxes, fontsize=FS_ANN, va="center", ha="left", linespacing=1.45)
    handles = [Patch(fc=TP_C, ec="k", label="TP (both)"), Patch(fc=FP_C, label="FP, false positive (mask only)"),
               Patch(fc=FN_C, label="FN, false negative (reference only)"), Patch(fc="black", label="TN")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.45, 0.06), fontsize=FS_LEG)
    save(fig, "fig2_segmentation.png")


# ================================================================== Fig 3
def fig3():
    succ = [roi for roi in ROIS if ADA[roi]["accepted"] == "True" and fnum(ADA[roi]["error_pp"]) <= TOL]
    n = len(succ)
    fig = plt.figure(figsize=(20, 6.0 * n))
    gs = fig.add_gridspec(n, 3, width_ratios=[1, 1, 1.15], wspace=0.06, hspace=0.22)
    for i, roi in enumerate(succ):
        sp = REG[roi]["specimen"]; r = ADA[roi]
        img = disp(raw(roi, "bse_low")); m = MASK[(roi, "bse_low")]
        a0, a1, a2 = (fig.add_subplot(gs[i, j]) for j in range(3))
        a0.imshow(img, cmap="gray"); a1.imshow(errmap(m, LAB[roi]), cmap=ERR_CMAP, vmin=0, vmax=3, interpolation="nearest")
        for a in (a0, a1, a2):
            noax(a)
        a1.set_xlabel(f"IoU {iou(m, LAB[roi]):.2f}", fontsize=FS_ANN, labelpad=4)
        if i == 0:
            a0.set_title("BSE-low", fontsize=FS_AX, pad=8); a1.set_title("FP / FN map", fontsize=FS_AX, pad=8)
        rowid(a0, "ABCD"[i], sp, roi)
        cum = 0.0; hist = []
        for st in r["requested"].split(";"):
            cum += cost(roi, st); hist.append(f"{st.replace('_', '-').upper().replace('LOW', 'low')} ({cum/1e6:.2f}×10⁶)")
        a2.text(0.03, 0.5,
                "Sequence: " + " → ".join(h.split(' ')[0] for h in hist) +
                f"\nCumulative cost: {cum/1e6:.2f}×10⁶"
                f"\nMask (BSE-low): {pct(fnum(r['low_pred']))}"
                f"\nFused BSE+SE: {pct(fnum(r['prediction_fraction']))}"
                f"\nReference: {pct(fnum(r['reference_fraction']))}"
                f"\n|Error|: {fnum(r['error_pp']):.1f} pp"
                f"\nDecision: {DLOW} = {fnum(r['mask_risk_low_se']):.2f} ≤ T = 0.70 → ACCEPT",
                fontsize=FS_ANN, va="center", transform=a2.transAxes, linespacing=1.45)
    handles = [Patch(fc=TP_C, ec="k", label="TP"), Patch(fc=FP_C, label="FP (mask only)"),
               Patch(fc=FN_C, label="FN (reference only)"), Patch(fc="black", label="TN")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.40, 0.06), fontsize=FS_LEG)
    save(fig, "fig3_success.png")
    return succ


# ================================================================== Fig 4
def outcome_style(r, err=None):
    acc = r["accepted"] == "True"
    e = fnum(r["error_pp"]) if err is None else err
    if not acc:
        return dict(facecolors=C_AB, edgecolors="black")
    return dict(facecolors=(C_WS if fnum(r["error_pp"]) > TOL else C_OK), edgecolors="black")


def outcome_handles():
    h = [plt.Line2D([], [], marker="o", ls="", ms=14, mfc=C_OK, mec="k", label="Accepted, ≤5 pp"),
         plt.Line2D([], [], marker="o", ls="", ms=14, mfc=C_WS, mec="k", label="Wrong stop (>5 pp)"),
         plt.Line2D([], [], marker="o", ls="", ms=14, mfc="white", mec="k", mew=2, label="Abstained")]
    h += [plt.Line2D([], [], marker=SPEC_MK[sp], ls="", ms=14, mfc="#7F7F7F", mec="k", label=sp) for sp in SPECIMENS]
    return h


def fig4():
    fig = plt.figure(figsize=(27, 17))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.72], hspace=0.30)
    top = gs[0].subgridspec(1, 3, wspace=0.30)
    # (A)
    ax = fig.add_subplot(top[0])
    for roi in ROIS:
        r = ADA[roi]; sp = REG[roi]["specimen"]
        ax.scatter(fnum(r["mask_risk_low_se"]), fnum(by["METRIX_pair"][roi]["error_pp"]), s=260, marker=SPEC_MK[sp],
                   linewidths=2.0, zorder=3, **outcome_style(r))
    ax.axvline(0.70, color="k", ls="--", lw=2.5); ax.axhline(TOL, color="#7F7F7F", ls=":", lw=2.5)
    ax.text(0.712, 30, "T = 0.70", fontsize=FS_ANN)
    ax.set_xlabel(f"Mask disagreement {DLOW}"); ax.set_ylabel("|Error| low-dwell fused (pp)")
    ax.set_xlim(0.47, 0.96); ax.set_ylim(-1.5, 44)
    sty(ax); plab(ax, "A", x=-0.16)
    # (B)
    ax = fig.add_subplot(top[1])
    ax.fill_between([0, 32], 0, 32, color="#FDE0DD", zorder=0)
    ax.fill_between([-55, 0], -36, 0, color="#FDE0DD", zorder=0)
    for roi in ROIS:
        r = ADA[roi]; sp = REG[roi]["specimen"]; ref = fnum(r["reference_fraction"])
        ax.scatter((fnum(r["low_pred"]) - ref) * 100, (fnum(r["se_pred"]) - ref) * 100, s=260, marker=SPEC_MK[sp],
                   linewidths=2.0, zorder=3, **outcome_style(r))
    ax.axhline(0, color="k", lw=1.5); ax.axvline(0, color="k", lw=1.5)
    ax.set_xlim(-55, 32); ax.set_ylim(-36, 32)
    ax.text(2, 27, "same sign (+)", fontsize=FS_ANN); ax.text(-53, -4, "same sign (−)", fontsize=FS_ANN, va="top")
    ax.set_xlabel("BSE-low signed error (pp)"); ax.set_ylabel("SE-cal. signed error (pp)")
    sty(ax); plab(ax, "B", x=-0.16)
    # (C)
    ax = fig.add_subplot(top[2])
    x = 0; ticks = []; labels = []
    for sp in SPECIMENS:
        rr = [roi for roi in ROIS if REG[roi]["specimen"] == sp]
        x0 = x
        for roi in rr:
            r = ADA[roi]; e = fnum(r["error_pp"]); acc = r["accepted"] == "True"
            ax.bar(x, e, width=0.8, color=(C_WS if e > TOL else C_OK) if acc else "white", edgecolor="black",
                   hatch=None if acc else "//", lw=2.0)
            ticks.append(x); labels.append(code(roi, sp).split("-")[1]); x += 1
        es = [fnum(ADA[q]["error_pp"]) for q in rr if ADA[q]["accepted"] == "True"]
        ax.text(x0 + 1.5, 47, f"{sp}\n{np.mean(es):.1f} pp", ha="center", va="top", fontsize=FS_ANN, color="black")
        x += 0.6
    ax.axhline(TOL, color="#7F7F7F", ls=":", lw=2.5)
    ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=90)
    ax.set_ylim(0, 48); ax.set_xlim(-0.7, x - 0.9); ax.set_ylabel("|Error| v1 output (pp)")
    sty(ax); plab(ax, "C", x=-0.14)
    fig.legend(handles=outcome_handles(), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.955), fontsize=FS_LEG,
               columnspacing=1.4)
    # (D)
    bot = gs[1].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.25], wspace=0.06)
    roi = "AsCast_Detail_Nital"; r = ADA[roi]; p = by["METRIX_pair"][roi]
    img = disp(raw(roi, "bse_low"))
    panels = [(img, "gray", "BSE-low image"),
              (overlay(img, MASK[(roi, "bse_low")]), None, f"BSE-low mask {pct(fnum(r['low_pred']))}"),
              (overlay(disp(raw(roi, "se_low")), MASK[(roi, "se_low")], col=(0.0, 0.62, 0.45)), None,
               f"SE-low mask {pct(fnum(r['se_raw']))} (cal. {pct(fnum(r['se_pred']))})"),
              (LAB[roi], "gray", f"Reference {pct(fnum(r['reference_fraction']))}")]
    for k, (a, cm, t) in enumerate(panels):
        ax = fig.add_subplot(bot[k])
        ax.imshow(a, cmap=cm, interpolation="nearest" if a.dtype == bool else "antialiased"); noax(ax)
        ax.set_xlabel(t, fontsize=FS_ANN, labelpad=4)
        if k == 0:
            rowid(ax, "D", "AsCast", roi)
    ax = fig.add_subplot(bot[4]); noax(ax)
    ax.text(0.05, 0.5,
            f"{DLOW} = {fnum(r['mask_risk_low_se']):.2f} > T = 0.70\n"
            f"v1: acquire BSE-high\n  ({DHIGH} = {fnum(r['mask_risk_high_se']):.2f}) → ABSTAIN\n"
            f"Fused BSE+SE: {pct(fnum(p['prediction_fraction']))}\n"
            f"Reference: {pct(fnum(r['reference_fraction']))}\n"
            f"Always-accept pair:\n  wrong stop, |Error| {fnum(p['error_pp']):.1f} pp",
            fontsize=FS_ANN, va="center", transform=ax.transAxes, linespacing=1.5)
    save(fig, "fig4_failures.png")


# ================================================================== Fig 5
def fig5():
    fig = plt.figure(figsize=(27, 24))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 0.8], hspace=0.16)
    top = gs[0].subgridspec(1, 3, width_ratios=[1.5, 1.0, 1.0], wspace=0.08)
    y = np.arange(len(ROIS))[::-1]
    codes = [code(roi, REG[roi]["specimen"]) for roi in ROIS]
    ax = fig.add_subplot(top[0])
    for yi, roi in zip(y, ROIS):
        r = ADA[roi]; req = "bse_high" in r["requested"]
        fl, fh, rf = (100 * fnum(r[k]) for k in ("fused_low_se", "fused_high_se", "reference_fraction"))
        if not req:
            ax.axhspan(yi - 0.45, yi + 0.45, fc="#F0F0F0", hatch="//", ec="#C8C8C8", lw=0, zorder=0)
        ax.plot([fl, fh], [yi, yi], color="#4D4D4D", lw=3, zorder=1)
        ax.scatter(fl, yi, marker="o", s=240, c="white", edgecolors="k", linewidths=2.2, zorder=3)
        ax.scatter(fh, yi, marker="s", s=220, c=("#0072B2" if req else "#7F7F7F"), edgecolors="k", linewidths=1.5, zorder=3)
        ax.scatter(rf, yi, marker="*", s=520, c="black", zorder=4)
    ax.set_yticks(y); ax.set_yticklabels(codes); ax.set_ylim(-0.6, len(ROIS) - 0.4)
    ax.set_xlabel("Carbide area fraction (%)"); ax.set_xlim(15, 66)
    sty(ax); plab(ax, "A", x=-0.12)
    ax = fig.add_subplot(top[1])
    for yi, roi in zip(y, ROIS):
        r = ADA[roi]; req = "bse_high" in r["requested"]; rf = fnum(r["reference_fraction"])
        el, eh = abs(fnum(r["fused_low_se"]) - rf) * 100, abs(fnum(r["fused_high_se"]) - rf) * 100
        d = eh - el
        ax.barh(yi, d, height=0.7, color=("#0072B2" if req else "#BFBFBF"), hatch=None if req else "//",
                edgecolor="black", lw=1.5)
        ax.text(2.2, yi, f"{el:.1f}→{eh:.1f}", va="center", fontsize=FS_ANN)
    ax.axvline(0, color="k", lw=2)
    ax.set_yticks(y); ax.set_yticklabels([]); ax.set_ylim(-0.6, len(ROIS) - 0.4)
    ax.set_xlim(-8.5, 9.5); ax.set_xlabel("Δ|Error| (pp)")
    sty(ax); plab(ax, "B", x=-0.03)
    ax = fig.add_subplot(top[2])
    for yi, roi in zip(y, ROIS):
        pair = cost(roi, "bse_low") + cost(roi, "se_low"); hi = cost(roi, "bse_high")
        req = "bse_high" in ADA[roi]["requested"]
        ax.barh(yi, pair / 1e6, height=0.7, color="#56B4E9", edgecolor="black", lw=1.2)
        ax.barh(yi, hi / 1e6, left=pair / 1e6, height=0.7, color="#0072B2" if req else "#BFBFBF",
                hatch=None if req else "//", edgecolor="black", lw=1.2)
    ax.set_yticks(y); ax.set_yticklabels([]); ax.set_ylim(-0.6, len(ROIS) - 0.4)
    ax.set_xlim(0, 13); ax.set_xlabel("Cost proxy (×10⁶)")
    sty(ax); plab(ax, "C", x=-0.03)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=15, mfc="white", mec="k", mew=2, label="Low-dwell (BSE-low + SE-low)"),
               plt.Line2D([], [], marker="s", ls="", ms=14, mfc="#0072B2", mec="k", label="+ BSE-high (acquired)"),
               Patch(fc="#BFBFBF", hatch="//", ec="black", label="+ BSE-high (retrospective)"),
               plt.Line2D([], [], marker="*", ls="", ms=22, c="black", label="Reference"),
               Patch(fc="#56B4E9", ec="black", label="Pair cost")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.965), fontsize=FS_LEG, columnspacing=1.4)
    roi = "Q980_9h_AC_Overview_Nital"; sp = REG[roi]["specimen"]
    sl = (slice(300, 556), slice(300, 556))
    bot = gs[1].subgridspec(1, 4, wspace=0.05)
    for k, v in enumerate(["bse_low", "bse_high"]):
        nm = "BSE-low" if v == "bse_low" else "BSE-high"
        a = disp(raw(roi, v))
        ax = fig.add_subplot(bot[k]); ax.imshow(a, cmap="gray"); noax(ax)
        ax.add_patch(plt.Rectangle((sl[1].start, sl[0].start), 256, 256, fill=False, ec="#E69F00", lw=3))
        ax.set_xlabel(f"{nm} | {REG[roi]['views'][v]['dwell_s']*1e6:g} µs | mask {pct(MASK[(roi, v)].mean())}",
                      fontsize=FS_ANN, labelpad=4)
        if k == 0:
            rowid(ax, "D", sp, roi)
        ax2 = fig.add_subplot(bot[2 + k]); ax2.imshow(overlay(a[sl], MASK[(roi, v)][sl]), interpolation="nearest"); noax(ax2)
        ax2.set_xlabel(f"{nm} zoom 256×256 px + mask", fontsize=FS_ANN, labelpad=4)
        if k == 0:
            plab(ax2, "E", x=-0.03)
    n_changed = sum(1 for roi in ROIS if (abs(fnum(ADA[roi]["fused_low_se"]) - fnum(ADA[roi]["reference_fraction"])) * 100 <= TOL)
                    != (abs(fnum(ADA[roi]["fused_high_se"]) - fnum(ADA[roi]["reference_fraction"])) * 100 <= TOL))
    save(fig, "fig5_additional_acquisition.png")
    return n_changed


# ================================================================== Fig 6
def fig6():
    fig = plt.figure(figsize=(28, 11))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1], wspace=0.22)
    ax = fig.add_subplot(gs[0]); axw = fig.add_subplot(gs[1])
    xs = []; x = 0; lab = []; miss_meas = miss_u1 = 0; groups = []
    for sp in SPECIMENS:
        x0 = x
        for roi in [q for q in ROIS if REG[q]["specimen"] == sp]:
            t = U1T5[roi]
            f = 100 * fnum(t["estimate"]); rf = 100 * fnum(t["reference_fraction"])
            mlo, mhi = 100 * fnum(t["meas_interval_lo"]), 100 * fnum(t["meas_interval_hi"])
            ulo, uhi = max(0.0, 100 * fnum(t["interval_lo"])), min(100.0, 100 * fnum(t["interval_hi"]))
            ax.add_patch(plt.Rectangle((x - 0.34, ulo), 0.68, uhi - ulo, fc="#C6DBEF", ec="#0072B2", lw=1.5, zorder=1))
            ax.plot([x, x], [mlo, mhi], color="#0072B2", lw=9, solid_capstyle="butt", zorder=2)
            ax.plot([x - 0.3, x + 0.3], [f, f], color="black", lw=4, zorder=3)
            mm = not (mlo <= rf <= mhi); mu = not (ulo <= rf <= uhi)
            miss_meas += mm; miss_u1 += mu
            col = "#D55E00" if mu else ("#E69F00" if mm else "#009E73")
            ax.scatter(x, rf, marker="*", s=650, c=col, edgecolors="k", lw=1.2, zorder=4)
            xs.append(x); lab.append(code(roi, sp)); x += 1
        groups.append((x0, x - 1, sp)); x += 0.6
    for a0, a1, sp in groups:
        ax.text((a0 + a1) / 2, 98, sp, ha="center", va="top", fontsize=FS_ANN, color=SPEC_COL[sp])
    ax.set_xticks(xs); ax.set_xticklabels(lab, rotation=90)
    ax.set_ylim(0, 100); ax.set_xlim(-0.7, x - 0.9); ax.set_ylabel("Carbide area fraction (%)")
    sty(ax); plab(ax, "A", x=-0.06)
    yy = np.arange(len(lab))
    for i, roi in enumerate([q for sp in SPECIMENS for q in ROIS if REG[q]["specimen"] == sp]):
        t = U1T5[roi]
        axw.barh(i, fnum(t["half_width_pp"]), height=0.75, color="#C6DBEF", ec="#0072B2", lw=1.5)
        axw.barh(i, fnum(t["u_meas_pp"]), height=0.4, color="#0072B2")
    axw.set_yticks(yy); axw.set_yticklabels(lab); axw.set_ylim(12.8, -0.6)
    axw.axvline(5, color="k", ls="--", lw=2.5); axw.text(5.4, 12.25, f"{TAU} = 5 pp", fontsize=FS_ANN, va="center")
    axw.set_xlabel("Half-width (pp)"); axw.set_xlim(0, 30)
    sty(axw); plab(axw, "B", x=-0.18)
    handles = [plt.Line2D([], [], color="black", lw=4, label="Fused estimate f"),
               plt.Line2D([], [], color="#0072B2", lw=9, label=r"Image-only f ± $u_{\mathrm{meas}}$"),
               Patch(fc="#C6DBEF", ec="#0072B2", label="U1 envelope f ± half-width"),
               plt.Line2D([], [], marker="*", ls="", ms=24, mfc="#009E73", mec="k", label="Reference inside both"),
               plt.Line2D([], [], marker="*", ls="", ms=24, mfc="#E69F00", mec="k", label="Outside image-only"),
               plt.Line2D([], [], marker="*", ls="", ms=24, mfc="#D55E00", mec="k", label="Outside U1 envelope")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=FS_LEG, columnspacing=1.6)
    save(fig, "fig6_uncertainty.png")
    return miss_meas, miss_u1


# ================================================================== Fig 7
def fig7():
    seeds = sorted({r["policy"] for r in rnd})
    r_mae = [fnum(psum[s]["mae_pp"]) for s in seeds]
    r_ws = [sum(1 for r in rnd if r["policy"] == s and r["wrong_stop"] == "True") for s in seeds]
    r_cost = [fnum(psum[s]["total_cost_proxy_all_rois"]) for s in seeds]
    dpol = {r["policy"]: r for r in load_csv(REPO / "results" / "supplementary" / "d_policy_comparison.csv")}
    ia = dpol["pair_gate_immediate_abstain_no_upgrade"]
    P = [("v1 adaptive (T=0.70)", "frozen_METRIX_adaptive_v1", "#0072B2"),
         ("Immediate abstention (T=0.70)", "IMMEDIATE", "#56B4E9"),
         ("Low-dwell pair", "low_dwell_pair", "#BFBFBF"),
         ("Always BSE-low", "always_bse_low", "#BFBFBF"),
         ("Always BSE-high", "always_bse_high", "#BFBFBF"),
         ("Calibrated SE", "calibrated_se", "#BFBFBF"),
         ("Training mean", "training_mean", "#7F7F7F"),
         ("Random (20 seeds)", None, "#CC79A7"),
         (f"U1 {TAU}=5 pp (pre-reg.)", "METRIX-U1_tau5", "#009E73"),
         (f"U1 {TAU}=20 pp", "METRIX-U1_tau20", "#7FD1B9"),
         (f"U1 {TAU}=25 pp", "METRIX-U1_tau25", "#7FD1B9")]
    vals = []
    for name, key, col in P:
        if key == "IMMEDIATE":
            vals.append((name, col, fnum(ia["all_region_mae_pp"]), 0, fnum(ia["coverage"]), 0,
                         round(fnum(ia["wrong_stop_fraction_of_all"]) * 12), 0, fnum(ia["total_cost_proxy"]), 0))
        elif key is None:
            vals.append((name, col, np.mean(r_mae), np.std(r_mae), 1.0, 0, np.mean(r_ws), np.std(r_ws), np.mean(r_cost), np.std(r_cost)))
        else:
            c = u1cmp[key]
            ws = c["wrong_stops_5pp"]
            ws = fnum(ws) if ws != "" else fnum(c["wrong_stop_all_5pp"]) * 12
            vals.append((name, col, fnum(c["all_region_macro_mae_pp"]), 0, fnum(c["coverage"]), 0, ws, 0, fnum(c["total_cost_proxy"]), 0))
    fig, axs = plt.subplots(1, 4, figsize=(32, 13.5), sharey=True, gridspec_kw=dict(wspace=0.10))
    y = np.arange(len(vals))[::-1]
    metr = [(2, 3, "All-region MAE (pp)", "{:.2f}", 22), (4, 5, "Coverage", "{:.2f}", 1.35),
            (6, 7, "Wrong stops (n)", "{:.0f}", 19), (8, 9, "Cost proxy (×10⁶)", "{:.1f}", 190)]
    for k, (ax, (i, j, t, fmt, xmax)) in enumerate(zip(axs, metr)):
        for yi, v in zip(y, vals):
            val = v[i] / (1e6 if i == 8 else 1); sd = v[j] / (1e6 if i == 8 else 1)
            ax.barh(yi, val, height=0.72, color=v[1], edgecolor="black", lw=1.5,
                    xerr=sd if sd > 1e-9 else None, capsize=6, error_kw=dict(lw=2))
            lbl = fmt.format(val) + (f" ± {fmt.format(sd)}" if sd > 0.005 else "")
            if i == 6 and v[0].startswith("Random"):
                lbl = f"{val:.1f} ± {sd:.1f}"
            ax.text(val + xmax * 0.015, yi, lbl, va="center", fontsize=FS_ANN)
        ax.set_xlim(0, xmax); ax.set_xlabel(t)
        sty(ax); plab(ax, "ABCD"[k], x=-0.02 if k else -0.02)
    axs[0].set_yticks(y); axs[0].set_yticklabels([v[0] for v in vals])
    axs[0].axvline(vals[0][2], color="#0072B2", ls="--", lw=2)
    iu = [k for k, v in enumerate(vals) if v[0].startswith(f"U1 {TAU}=5")][0]
    axs[2].text(1.4, y[iu], "0 wrong stops at 0 coverage –\nnot superior", fontsize=FS_ANN, va="center", color="#00694D")
    save(fig, "fig7_policy_comparison.png")
    print("fig7 rows:", [(v[0], round(v[2], 2), round(v[4], 3), v[6], round(v[8] / 1e6, 2)) for v in vals])
    return dict(random_mae=(np.mean(r_mae), np.std(r_mae)), random_ws=(np.mean(r_ws), np.std(r_ws)),
                random_cost=(np.mean(r_cost), np.std(r_cost)))


# ================================================================== Fig 8
def fig8(rstats, succ):
    c = u1cmp
    v1 = c["frozen_METRIX_adaptive_v1"]
    per_spec = []
    for sp in SPECIMENS:
        rr = [ADA[q] for q in ROIS if REG[q]["specimen"] == sp]
        acc = [fnum(r["error_pp"]) for r in rr if r["accepted"] == "True"]
        per_spec.append(f"{sp}: {len(acc)}/4 accepted, MAE {np.mean(acc):.1f} pp")
    rows_ = [
        ("Area fraction (%)", "12/12 estimates in 0–100 % (21.5–45.7 %)", "2, 6", "PASS"),
        ("Segmentation mask", "BSE Otsu mask per view (frozen fold models)", "2, 3, 4", "PASS"),
        ("Reliability score", "1 − D (not calibrated); U1 ranges non-probabilistic", "4, 6", "PARTIAL"),
        ("Accept / acquire / abstain", "11 ACCEPT; 1 ACQUIRE → ABSTAIN", "3, 4", "PASS"),
        ("Acquisition sequence + cost", "BSE-low → SE-low → [BSE-high]; 20.55×10⁶", "1, 5, 7", "PASS"),
        ("MAE (pp)", f"all-region {fnum(v1['all_region_macro_mae_pp']):.2f}; accepted {fnum(v1['accepted_macro_mae_pp']):.2f}", "7", "PASS"),
        ("IoU", f"mean {fnum(psum['METRIX_adaptive']['iou']):.2f} (v1 output masks)", "2", "PASS"),
        ("Coverage", f"{fnum(v1['coverage']):.3f} (11/12)", "7", "PASS"),
        ("Wrong stops (5 pp)", f"{int(fnum(v1['wrong_stops_5pp']))}/12 ROIs (7/11 accepted)", "4, 7", "REPORTED (high)"),
        ("Per-specimen results", "\n".join(per_spec), "4", "PASS"),
        ("vs training mean / low / high",
         f"MAE 11.32 vs {fnum(c['training_mean']['all_region_macro_mae_pp']):.2f} / "
         f"{fnum(c['always_bse_low']['all_region_macro_mae_pp']):.2f} / {fnum(c['always_bse_high']['all_region_macro_mae_pp']):.2f}",
         "7", "PASS (better)"),
        ("vs equal-budget random", f"MAE 11.32 vs {rstats['random_mae'][0]:.2f} ± {rstats['random_mae'][1]:.2f}\n"
         f"wrong stops 7 vs {rstats['random_ws'][0]:.1f} ± {rstats['random_ws'][1]:.1f}", "7", "NOT BETTER (MAE)\n1 fewer wrong stop"),
        ("Recognize difficult cases,\nnot discard everything", f"v1: abstains 1/12 but 7 wrong stops\nU1 {TAU}=5 pp: abstains 12/12",
         "4, 7", f"PARTIAL (v1)\nFAIL (U1 {TAU}=5 pp)"),
        ("Successful accepts (≤5 pp)", "\n".join([", ".join(succ[:2]), ", ".join(succ[2:])]), "3", "4 of 12"),
    ]
    fig, ax = plt.subplots(figsize=(26, 19)); noax(ax)
    hdr = ["Requirement", "Measured number / artefact (frozen v1 unless stated)", "Fig.", "Status"]
    tab = ax.table(cellText=[list(r) for r in rows_], colLabels=hdr, colWidths=[0.24, 0.47, 0.07, 0.22],
                   cellLoc="left", bbox=[0, 0, 1, 1])
    tab.auto_set_font_size(False); tab.set_fontsize(FS_ANN)
    nlines = [max(cell.count("\n") + 1 for cell in r) for r in rows_]
    tot = 1.2 + sum(nlines)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#7F7F7F"); cell.set_linewidth(1.5)
        cell.get_text().set_fontweight("bold"); cell.get_text().set_fontfamily("Times New Roman")
        cell.set_height((1.2 if i == 0 else nlines[i - 1]) / tot)
        cell.PAD = 0.02
        if i == 0:
            cell.set_facecolor("#000000"); cell.get_text().set_color("white")
        elif j == 3:
            s_ = rows_[i - 1][3]
            cell.set_facecolor("#D9F0D3" if s_.startswith("PASS") else ("#FDE0DD" if ("NOT" in s_ or "FAIL" in s_) else "#FFF3CD"))
    save(fig, "fig8_requirements.png")


# ================================================================== A0 poster panels (placed 1:1)
# Each panel is drawn at the PHYSICAL size it occupies on the A0 poster (poster/build_poster.py
# places them at exactly this width), so the font sizes below are the printed sizes in pt.
# No bbox_inches="tight": the saved canvas size equals the placed size.
PP = OUT / "poster_panels"
P_TICK, P_AX, P_PANEL, P_ANN = 27, 33, 40, 26
MMI = 1 / 25.4
COLW_MM = (841.0 - 2 * 24.0 - 18.0) / 2      # poster column width (387.5 mm)
FULLW_MM = 841.0 - 2 * 24.0                    # poster full content width (793 mm)
CROP = slice(224, 800)                         # central 576 rows of the 1024 x 1024 ROI (16:9 tiles, display only)
ASP = 576 / 1024
PANEL_AUDIT = {}


def pfig(w_mm, h_mm):
    return plt.figure(figsize=(w_mm * MMI, h_mm * MMI), facecolor="white")


def pax(fig, x, y, w, h):
    """Axes in mm, origin top-left of the panel canvas."""
    W_, H_ = fig.get_size_inches() / MMI
    return fig.add_axes([x / W_, 1 - (y + h) / H_, w / W_, h / H_])


def ptext(fig, x, y, s, size=P_ANN, **kw):
    W_, H_ = fig.get_size_inches() / MMI
    return fig.text(x / W_, 1 - y / H_, s, fontsize=size, fontweight="bold", va=kw.pop("va", "top"), **kw)


def psave(fig, name, pdf=False):
    from matplotlib.text import Text
    PP.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    sizes = sorted({round(t.get_fontsize(), 1) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()})
    w_mm, h_mm = (fig.get_size_inches() / MMI).round(1)
    fig.savefig(PP / name, dpi=300, facecolor="white", edgecolor="white")
    if pdf:  # vector copy only for charts (image panels make 25 MB PDFs)
        fig.savefig((PP / name).with_suffix(".pdf"), facecolor="white", edgecolor="white")
    plt.close(fig)
    PANEL_AUDIT[name] = dict(width_mm=float(w_mm), height_mm=float(h_mm), font_sizes_pt=sizes,
                             min_font_pt=min(sizes) if sizes else None)
    print("poster panel", name, PANEL_AUDIT[name])


def tile(fig, x, y, w, a, **kw):
    ax = pax(fig, x, y, w, w * ASP)
    ax.imshow(a, **kw); noax(ax)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(1.5); s.set_color("black")
    return ax


def poster_segmentation():
    sel = ["AsCast_Detail_Vilella", "Q980_0h_WC_Overview_Nital"]
    W_ = COLW_MM; g = 4.0; tw = (W_ - 3 * g) / 4; th = tw * ASP
    rowh = 14 + th + 13 + 7
    H_ = 15 + len(sel) * rowh + 16
    fig = pfig(W_, H_)
    for j, h in enumerate(["BSE-low", "Mask overlay", "Reference", "FP / FN map"]):
        ptext(fig, j * (tw + g) + tw / 2, 1.5, h, P_AX, ha="center")
    for i, roi in enumerate(sel):
        sp = REG[roi]["specimen"]; r = ADA[roi]
        img = disp(raw(roi, "bse_low"))[CROP]; m = MASK[(roi, "bse_low")]; ref = LAB[roi]
        y0 = 15 + i * rowh
        e = fnum(r["error_pp"]); acc = r["accepted"] == "True"
        verdict = ("ACCEPT, correct" if e <= TOL else "ACCEPT, wrong stop") if acc else "ABSTAIN"
        ptext(fig, 0, y0, f"({'AB'[i]})", P_PANEL, va="top")
        ptext(fig, 24, y0 + 1.5, f"{sp} {short(roi, sp).replace('_', ' ')}: |error| {e:.1f} pp \u2192 {verdict}",
              P_ANN, color=(C_OK if (acc and e <= TOL) else C_WS))
        yt = y0 + 15
        tile(fig, 0, yt, tw, img, cmap="gray")
        tile(fig, tw + g, yt, tw, overlay(img, m[CROP]))
        tile(fig, 2 * (tw + g), yt, tw, ref[CROP], cmap="gray", interpolation="nearest")
        tile(fig, 3 * (tw + g), yt, tw, errmap(m, ref)[CROP], cmap=ERR_CMAP, vmin=0, vmax=3, interpolation="nearest")
        for j, t in enumerate([f"{REG[roi]['views']['bse_low']['dwell_s']*1e6:g} \u00b5s dwell", f"Mask {pct(m.mean())}",
                               f"Ref. {pct(ref.mean())}", f"IoU {iou(m, ref):.2f}"]):
            ptext(fig, j * (tw + g) + tw / 2, yt + th + 1.5, t, P_ANN, ha="center")
    handles = [Patch(fc=TP_C, ec="k", label="TP"), Patch(fc=FP_C, ec="k", label="FP (mask only)"),
               Patch(fc=FN_C, ec="k", label="FN (ref. only)"), Patch(fc="black", label="TN")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=P_ANN,
               frameon=False, columnspacing=1.2, handlelength=1.2)
    psave(fig, "p_segmentation.png")


def poster_gross_failure():
    roi = "AsCast_Detail_Nital"; r = ADA[roi]; p = by["METRIX_pair"][roi]
    W_ = COLW_MM; g = 4.0; tw = (W_ - 3 * g) / 4; th = tw * ASP
    H_ = 15 + th + 13 + 2 * 11 + 2
    fig = pfig(W_, H_)
    ptext(fig, 0, 0, "(C)", P_PANEL)
    ptext(fig, 24, 1.5, f"Gross failure: AsCast Detail Nital (pair |error| {fnum(p['error_pp']):.1f} pp)",
          P_ANN, color=C_WS)
    img = disp(raw(roi, "bse_low"))[CROP]
    tile(fig, 0, 15, tw, img, cmap="gray")
    tile(fig, tw + g, 15, tw, overlay(img, MASK[(roi, "bse_low")][CROP]))
    tile(fig, 2 * (tw + g), 15, tw, overlay(disp(raw(roi, "se_low"))[CROP], MASK[(roi, "se_low")][CROP], col=(0.0, 0.62, 0.45)))
    tile(fig, 3 * (tw + g), 15, tw, LAB[roi][CROP], cmap="gray", interpolation="nearest")
    for j, t in enumerate(["BSE-low", f"BSE {pct(fnum(r['low_pred']))}", f"SE {pct(fnum(r['se_raw']))}",
                           f"Ref. {pct(fnum(r['reference_fraction']))}"]):
        ptext(fig, j * (tw + g) + tw / 2, 15 + th + 1.5, t, P_ANN, ha="center")
    ptext(fig, 0, 15 + th + 13,
          f"{DLOW} = {fnum(r['mask_risk_low_se']):.2f} > T = 0.70 \u2192 REQUEST BSE-high;\n"
          f"{DHIGH} = {fnum(r['mask_risk_high_se']):.2f} > T \u2192 ABSTAIN (correctly flagged)", P_ANN, linespacing=1.3)
    psave(fig, "p_gross_failure.png")


def poster_bse_compare():
    roi = "Q980_9h_AC_Overview_Nital"; sp = REG[roi]["specimen"]
    W_ = COLW_MM; g = 4.0; tw = (W_ - 3 * g) / 4; th = tw * ASP
    H_ = 15 + th + 13 + 2 * 11 + 2
    fig = pfig(W_, H_)
    ptext(fig, 0, 0, "(D)", P_PANEL)
    ptext(fig, 24, 1.5, f"Extra acquisition: {sp} {short(roi, sp).replace('_', ' ')}", P_ANN)
    zr, zc = slice(300, 444), slice(300, 556)              # 256 x 144 px zoom (same aspect as the tiles)
    n_changed = sum(1 for q in ROIS if (abs(fnum(ADA[q]["fused_low_se"]) - fnum(ADA[q]["reference_fraction"])) * 100 <= TOL)
                    != (abs(fnum(ADA[q]["fused_high_se"]) - fnum(ADA[q]["reference_fraction"])) * 100 <= TOL))
    for k, v in enumerate(["bse_low", "bse_high"]):
        nm = "BSE-low" if v == "bse_low" else "BSE-high"
        a = disp(raw(roi, v))
        ax = tile(fig, k * (tw + g), 15, tw, a[CROP], cmap="gray")
        ax.add_patch(plt.Rectangle((zc.start, zr.start - CROP.start), 256, 144, fill=False, ec="#E69F00", lw=3))
        tile(fig, (2 + k) * (tw + g), 15, tw, overlay(a[zr, zc], MASK[(roi, v)][zr, zc]), interpolation="nearest")
        ptext(fig, k * (tw + g) + tw / 2, 15 + th + 1.5,
              f"{nm} {REG[roi]['views'][v]['dwell_s']*1e6:g} \u00b5s", P_ANN, ha="center")
        ptext(fig, (2 + k) * (tw + g) + tw / 2, 15 + th + 1.5, f"Mask {pct(MASK[(roi, v)].mean())}", P_ANN, ha="center")
    ptext(fig, 0, 15 + th + 13, f"Zoom + mask (right pair). Ref. {pct(LAB[roi].mean())}.\nOver all 12 ROIs, BSE-high "
          f"changes the 5 pp outcome for {n_changed}/12.", P_ANN, linespacing=1.3)
    psave(fig, "p_bse_compare.png")
    return n_changed


def poster_policies():
    seeds = sorted({r["policy"] for r in rnd})
    r_mae = [fnum(psum[s]["mae_pp"]) for s in seeds]
    r_ws = [sum(1 for r in rnd if r["policy"] == s and r["wrong_stop"] == "True") for s in seeds]
    r_cost = [fnum(psum[s]["total_cost_proxy_all_rois"]) for s in seeds]
    dpol = {r["policy"]: r for r in load_csv(REPO / "results" / "supplementary" / "d_policy_comparison.csv")}
    ia = dpol["pair_gate_immediate_abstain_no_upgrade"]
    P = [("v1 (T = 0.70)", "frozen_METRIX_adaptive_v1", "#0072B2"),
         ("Random (mean \u00b1 SD)", None, "#CC79A7"),
         ("Immediate abstention", "IMMEDIATE", "#56B4E9"),
         ("Low-dwell pair", "low_dwell_pair", "#BFBFBF"),
         ("Calibrated SE", "calibrated_se", "#BFBFBF"),
         ("Fixed BSE-low", "always_bse_low", "#BFBFBF"),
         ("Fixed BSE-high", "always_bse_high", "#BFBFBF"),
         ("Training mean", "training_mean", "#7F7F7F"),
         (f"U1 {TAU} = 5 pp", "METRIX-U1_tau5", "#009E73"),
         (f"U1 {TAU} = 20 pp", "METRIX-U1_tau20", "#7FD1B9"),
         (f"U1 {TAU} = 25 pp", "METRIX-U1_tau25", "#7FD1B9")]
    vals = []
    for name, key, col in P:
        if key == "IMMEDIATE":
            vals.append((name, col, fnum(ia["all_region_mae_pp"]), 0, fnum(ia["coverage"]), 0,
                         round(fnum(ia["wrong_stop_fraction_of_all"]) * 12), 0, fnum(ia["total_cost_proxy"]), 0))
        elif key is None:
            vals.append((name, col, np.mean(r_mae), np.std(r_mae), 1.0, 0, np.mean(r_ws), np.std(r_ws), np.mean(r_cost), np.std(r_cost)))
        else:
            c = u1cmp[key]; ws = c["wrong_stops_5pp"]
            ws = fnum(ws) if ws != "" else fnum(c["wrong_stop_all_5pp"]) * 12
            vals.append((name, col, fnum(c["all_region_macro_mae_pp"]), 0, fnum(c["coverage"]), 0, ws, 0, fnum(c["total_cost_proxy"]), 0))
    W_ = FULLW_MM; lab_w = 112.0; gap = 34.0; pw = (W_ - lab_w - gap - 6) / 2; ph = len(vals) * 8.6
    H_ = 2 * (15 + ph + 27) + 4
    fig = pfig(W_, H_)
    y = np.arange(len(vals))[::-1]
    metr = [(2, 3, "All-region MAE (pp)", "{:.2f}", 22, [0, 5, 10, 15, 20]),
            (4, 5, "Accepted coverage (fraction of 12 ROIs)", "{:.2f}", 1.32, [0, 0.25, 0.5, 0.75, 1.0]),
            (6, 7, "Wrong stops (n of 12, error > 5 pp)", "{:.0f}", 17.5, [0, 4, 8, 12, 16]),
            (8, 9, r"Cumulative cost proxy ($\times$10$^{6}$)", "{:.1f}", 185, [0, 50, 100, 150])]
    for k, (i, j, t, fmt, xmax, xt) in enumerate(metr):
        rr, cc = divmod(k, 2)
        ax = pax(fig, lab_w + cc * (pw + gap), 15 + rr * (15 + ph + 27), pw, ph)
        for yi, v in zip(y, vals):
            val = v[i] / (1e6 if i == 8 else 1); sd = v[j] / (1e6 if i == 8 else 1)
            ax.barh(yi, val, height=0.74, color=v[1], edgecolor="black", lw=1.5,
                    xerr=sd if sd > 1e-9 else None, capsize=6, error_kw=dict(lw=2.2))
            lbl = fmt.format(val) + (f" \u00b1 {fmt.format(sd)}" if sd > 0.005 else "")
            if i == 6 and v[0].startswith("Random"):
                lbl = f"{val:.1f} \u00b1 {sd:.1f}"
            if i == 6 and v[0].startswith(f"U1 {TAU} = 5"):
                lbl = "0 (0 accepted)"
            ax.text(val + sd + xmax * 0.015, yi, lbl, va="center", fontsize=P_ANN, fontweight="bold")
        if i == 2:
            ax.axvline(vals[0][2], color="#0072B2", ls="--", lw=2.2)
        ax.set_xlim(0, xmax); ax.set_ylim(-0.6, len(vals) - 0.4); ax.set_xticks(xt)
        ax.set_xlabel(t, labelpad=4)
        ax.set_yticks(y); ax.set_yticklabels([v[0] for v in vals] if cc == 0 else [])
        style_axis(ax, tick_size=P_TICK, label_size=P_AX)
        ax.text(0.0 if cc == 0 else -0.01, 1.015, f"({'ABCD'[k]})", transform=ax.transAxes,
                ha="left" if cc == 0 else "right", va="bottom", fontsize=P_PANEL, fontweight="bold", clip_on=False)
    psave(fig, "p_policies_2x2.png", pdf=True)
    print("poster fig7 rows:", [(v[0], round(v[2], 2), round(v[4], 3), v[6], round(v[8] / 1e6, 2)) for v in vals])


def poster_panels():
    only = set(a for a in sys.argv[1:] if not a.startswith("--"))
    go = lambda k: (not only) or (k in only)  # noqa: E731
    if go("seg"): poster_segmentation()
    if go("gross"): poster_gross_failure()
    n = poster_bse_compare() if go("bse") else None
    if go("pol"): poster_policies()
    old = json.loads((PP / "panel_audit.json").read_text()) if (PP / "panel_audit.json").exists() else {}
    PANEL_AUDIT.update({k: v for k, v in old.get("panels", {}).items() if k not in PANEL_AUDIT})
    if n is None: n = old.get("bse_high_5pp_status_changes")
    (PP / "panel_audit.json").write_text(json.dumps(dict(
        note="Panels are drawn at their placed poster size; font sizes are printed sizes (pt) on the A0 poster.",
        bse_high_5pp_status_changes=n, panels=PANEL_AUDIT), indent=2))


if __name__ == "__main__":
    if "--poster" in sys.argv:
        poster_panels()
        sys.exit(0)
    only = set(sys.argv[1:])
    run = lambda n: (not only) or (n in only)  # noqa: E731
    succ = [r for r in ROIS if ADA[r]["accepted"] == "True" and fnum(ADA[r]["error_pp"]) <= TOL]
    if run("1"): fig1()
    if run("2"): fig2()
    if run("3"): fig3()
    if run("4"): fig4()
    if run("5"): print("5pp status changes:", fig5())
    if run("6"): print("misses (image-only, U1):", fig6())
    rs = None
    if run("7") or run("8"): rs = fig7(); print("random:", rs)
    if run("8"): fig8(rs, succ)
