"""Summary figures for the 1.18 trust-layer submission (static PNG, light mode).

Palette: validated reference categorical slots 1-3 (blue, orange, aqua), which
pass all-pairs CVD checks. Starter = orange, trust layer = blue, joint fit /
filter = aqua. Neutral gray for references (oracle, physics bound).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FIG = ROOT / "figures"
STARTER = ROOT.parent / "repos" / "DL4EM_michack3-trustworthy-atoms" / "outputs"
DATA = ROOT.parent / "repos" / "DL4EM_michack3-trustworthy-atoms" / "data" / "prepared"

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
YELLOW, MAGENTA = "#f2a600", "#ee7fac"  # slots 4-5: line charts only, always direct-labelled
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 150,
})


SUFFIX = ""


def apply_dark():
    """Switch to the palette's dark steps. Call before drawing."""
    global BLUE, ORANGE, AQUA, YELLOW, MAGENTA, INK, INK2, SUFFIX
    BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
    YELLOW, MAGENTA = "#d28e05", "#e24d8b"
    INK, INK2 = "#efefef", "#9c9c9c"
    SUFFIX = "_dark"
    bg = "#111418"
    plt.rcParams.update({
        "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg, "text.color": INK,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "grid.color": "#2a2f36", "legend.labelcolor": INK,
    })


def risk_coverage(per_image):
    d = per_image.sort_values(["image_confidence", "image_id"], ascending=[False, True])
    fail = (d.f1 < 0.8).to_numpy()
    n = np.arange(1, len(fail) + 1)
    return n / len(fail), np.cumsum(fail) / n


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8, color=INK)
    ax.plot([x], [y], "o", ms=4, color=color)


def panel_risk(ax, method="raw"):
    st = pd.read_csv(STARTER / "ladder500-test" / "per_image.csv")
    st = st[st.method == method]
    tr = pd.read_csv(OUT / "ladder500-test" / f"eval-{method}" / "per_image.csv")
    oracle = st.assign(image_confidence=st.f1)
    for df, c, name in [(st, ORANGE, "Starter confidence"), (tr, BLUE, "Trust layer"),
                        (oracle, GRAY, "Ideal ranking")]:
        x, y = risk_coverage(df)
        ax.plot(x, y, color=c, ls="--" if c == GRAY else "-", lw=1.5 if c == GRAY else 2, label=name)
    ax.set(xlabel="Images accepted (fraction, most confident first)",
           ylabel="Failure rate among accepted\n(image F1 < 0.8)", xlim=(0, 1), ylim=(0, 0.40))
    ax.set_title("a  Which images can be trusted? (raw finder)", loc="left", fontsize=9, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.6, 0.99), fontsize=8)


def panel_pass(ax):
    st = pd.read_csv(STARTER / "ladder500-test" / "per_image.csv")
    z = pd.read_csv(OUT / "ladder500-test" / "eval-raw_zfilter" / "per_image.csv")
    lv = sorted(st.noise_level.unique())
    x = np.arange(len(lv))
    for df, c, name in [(st[st.method == "raw"], ORANGE, "Raw finder (starter)"),
                        (z, BLUE, "Raw + physics filter (z > 5)"),
                        (st[st.method == "gaussian"], AQUA, "Gaussian-smoothed finder")]:
        y = df.groupby("noise_level").f1.apply(lambda f: (f >= 0.8).mean()).reindex(lv)
        ax.plot(x, y.values, color=c, marker="o", ms=4, label=name)
    ax.set_xticks(x, [s.split("-")[1] for s in lv])
    ax.set(xlabel="Noise level (dose decreasing)", ylabel="Images with F1 >= 0.8", ylim=(0, 1.03))
    ax.set_title("b  Rejecting unsupported peaks rescues noisy images", loc="left", fontsize=9, color=INK)
    ax.legend(loc="lower left", fontsize=8)


def panel_crlb(ax):
    L = pd.read_csv(OUT / "crlb-ladder500-test-every4" / "crlb_images.csv")
    g = L.groupby("noise_level")
    lv = sorted(L.noise_level.unique())
    x = np.arange(len(lv))
    ax.plot(x, g.err_raw.median().reindex(lv), color=ORANGE, marker="o", ms=4, label="Raw centroid")
    ax.plot(x, g.err_gaussian.median().reindex(lv), color=AQUA, marker="o", ms=4, label="Gaussian centroid")
    mle_path = OUT / "mle-ladder500-test" / "mle_columns.csv"
    if mle_path.exists():
        M = pd.read_csv(mle_path)
        m = M[M.method == "gauss_mle"].groupby("noise_level").err_after.mean().reindex(lv)
        ax.plot(x, m.values, color=BLUE, marker="o", ms=4, label="Joint Gaussian fit (ours)")
    ax.fill_between(x, 0, g.bound_px.median().reindex(lv), color=GRAY, alpha=0.25, lw=0)
    ax.text(x[-1] - 0.2, 0.06, "Below the Cramer-Rao limit:\nphysically impossible", ha="right", va="bottom",
            fontsize=8, color=INK2)
    ax.set_xticks(x, [s.split("-")[1] for s in lv])
    ax.set(xlabel="Noise level (dose decreasing)", ylabel="Mean position error (px)", ylim=(0, 1.2))
    ax.set_title("c  Position error vs the Cramer-Rao limit", loc="left", fontsize=9, color=INK)
    ax.legend(loc="upper left", fontsize=8)


def panel_edge(ax, idx=0):
    from atoms_challenge.data import read_manifest, read_sample
    D = DATA / "experimental"
    row = read_manifest(D, "test")[idx]
    image, truth = read_sample(D, row)
    det = pd.read_csv(OUT / "experimental" / "features_detections.csv")
    det = det[(det.image_id == row["image_id"]) & (det.method == "raw")]
    ax.imshow(image, cmap="gray")
    ax.scatter(truth[:, 0], truth[:, 1], s=40, facecolors="none", edgecolors=AQUA, lw=1, label="Reference label")
    fp = det[~det.is_tp]
    ax.scatter(fp.x, fp.y, s=28, marker="x", color=ORANGE, lw=1.5, label="'False' detection")
    ax.set_axis_off()
    ax.set_title("d  Real image: 'false' atoms are unlabelled edge columns", loc="left", fontsize=9, color=INK)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)


def end_labels(ax, items, gap):
    """Place line-end labels (name, x, y) without overlap; thin leader if moved."""
    items = sorted(items, key=lambda it: it[2])
    placed = []
    for name, x, y in items:
        ly = max(y, placed[-1] + gap) if placed else y
        placed.append(ly)
    shift = max(0.0, placed[-1] - max(it[2] for it in items)) / 2
    for (name, x, y), ly in zip(items, placed):
        ly -= shift
        ax.annotate(name, (x, y), xytext=(x + 0.35, ly), textcoords="data", va="center", fontsize=8,
                    color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5) if abs(ly - y) > gap / 3 else None)


def fig_audit():
    """Enhancer audit: F1 and error/CRLB per noise level, direct labels at line ends."""
    enh = [("raw", "Raw", ORANGE), ("gaussian", "Gaussian", AQUA), ("bm3d", "BM3D", BLUE),
           ("nlm", "Non-local means", YELLOW), ("tv", "Total variation", MAGENTA)]
    bound = pd.read_csv(OUT / "crlb-ladder30-test" / "crlb_images.csv").groupby("noise_level").bound_px.median()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True)
    lv = sorted(bound.index)
    x = np.arange(len(lv))
    lab1, lab2 = [], []
    for key, name, c in enh:
        pi = pd.read_csv(OUT / "audit-ladder-30" / f"eval-{key}" / "per_image.csv")
        f1 = pi.groupby("noise_level").f1.mean().reindex(lv)
        er = (pi.groupby("noise_level").mean_error_px.mean() / bound).reindex(lv)
        a1.plot(x, f1.values, color=c, marker="o", ms=3.5)
        a2.plot(x[1:], er.values[1:], color=c, marker="o", ms=3.5)
        lab1.append((name, x[-1], f1.values[-1]))
        lab2.append((name, x[-1], er.values[-1]))
    end_labels(a1, lab1, 0.03)
    end_labels(a2, lab2, 0.25)
    a2.axhline(1, color=GRAY, ls="--", lw=1.2)
    a2.annotate("Cramer-Rao limit", (x[1], 1), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2)
    for ax in (a1, a2):
        ax.set_xticks(x, [s.split("-")[1] for s in lv])
        ax.set_xlim(-0.3, len(lv) + 2.2)
        ax.set_xlabel("Noise level (dose decreasing)")
    a1.set(ylabel="Mean image F1", ylim=(0.5, 1.0))
    a2.set(ylabel="Mean position error / CRLB", ylim=(0, 6))
    a1.set_title("a  Detection: NLM erases columns at low dose", loc="left", fontsize=9, color=INK)
    a2.set_title("b  Precision: nothing beats physics; BM3D comes closest", loc="left", fontsize=9, color=INK)
    fig.savefig(FIG / f"fig2_enhancer_audit{SUFFIX}.png", dpi=200)
    print(FIG / f"fig2_enhancer_audit{SUFFIX}.png")


def main():
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.2), constrained_layout=True)
    panel_risk(axes[0, 0])
    panel_pass(axes[0, 1])
    panel_crlb(axes[1, 0])
    panel_edge(axes[1, 1])
    fig.savefig(FIG / "fig1_trust_layer.png", dpi=200)
    print(FIG / "fig1_trust_layer.png")
    fig_audit()


if __name__ == "__main__":
    main()


def export_panels():
    """Single panels at slide size for slides (figures/panels/)."""
    out = FIG / ("panels" + SUFFIX)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn, size in [("a_risk", panel_risk, (5.0, 3.6)), ("b_pass", panel_pass, (4.6, 3.6)),
                           ("c_crlb", panel_crlb, (4.6, 3.6)), ("d_edge", panel_edge, (4.2, 4.4))]:
        with plt.rc_context({"font.size": 10, "legend.fontsize": 9}):
            fig, ax = plt.subplots(figsize=size, constrained_layout=True)
            fn(ax)
            if ax.get_legend():
                for txt in ax.get_legend().get_texts():
                    txt.set_fontsize(9)
        ax.set_title(ax.get_title(loc="left")[3:], loc="left", fontsize=10, color=INK)
        fig.savefig(out / f"{name}.png", dpi=220)
        plt.close(fig)
    print(out)


if __name__ == "__main__" and "--panels" in __import__("sys").argv:
    if "--dark" in __import__("sys").argv:
        apply_dark()
        fig_audit()
    export_panels()
