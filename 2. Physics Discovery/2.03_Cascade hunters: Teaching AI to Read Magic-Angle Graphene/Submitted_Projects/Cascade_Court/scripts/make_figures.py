"""Figures of the write-up (docs/fig_real.png, docs/fig_scores.png) from submission/metrics.json and results/real.json.

Full page width (7.2 in), text 7-9 pt, colour-blind-safe colours, maps in viridis and a blue-orange diverging map centred on zero.
"""
import base64, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
FOCAL, ALARM, GREY, INK = "#0E5A8A", "#B4470F", "#6B6B6B", "#1D2127"
DIV = LinearSegmentedColormap.from_list("bo", ["#215A91", "#BDD6E8", "#F7F7F7", "#F4CEB0", "#A34912"])
SHORT = {"wong2020/fig1c_low_res": "Wong 2020", "oh2021/fig1c": "Oh 2021",
         "wong2020/fig1c_high_res": "Wong 2020 high-res", "choi2021natphys/fig4a": "Choi 2021 (AB)"}


def style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "pdf.fonttype": 42})


def unq(m, J, nV):
    q = np.frombuffer(base64.b64decode(m["b64"]), dtype=np.uint8).reshape(nV, J).astype(float)
    return m["lo"] + q / 255 * (m["hi"] - m["lo"])


def fig_real(R, path):
    r = R["panels"][0]
    V, nu = np.array(r["V"]), np.array(r["nu_fit"])
    J, nV = len(nu), len(V)
    D, Tm, Rs = unq(r["maps"]["data"], J, nV), unq(r["maps"]["theory"], J, nV), unq(r["maps"]["resid"], J, nV)
    fig = plt.figure(figsize=(7.2, 3.55))
    gs = fig.add_gridspec(2, 3, height_ratios=[2.0, 0.9], hspace=0.55, wspace=0.08)
    ext = [nu[0], nu[-1], V[0], V[-1]]
    titles = ["Measured", "Best IPT cascade", "Measured − theory"]
    axs = []
    for k, (M, cmap, t) in enumerate(zip((D, Tm, Rs), ("viridis", "viridis", DIV), titles)):
        ax = fig.add_subplot(gs[0, k])
        a = np.nanpercentile(np.abs(Rs), 99)
        lo_, hi_ = np.nanpercentile(np.r_[D.ravel(), Tm.ravel()], [1, 99.5])
        kw = dict(vmin=-a, vmax=a) if k == 2 else dict(vmin=lo_, vmax=hi_)
        ax.imshow(M, origin="lower", aspect="auto", extent=ext, cmap=cmap, interpolation="nearest", **kw)
        ax.set_title(t)
        ax.set_xlabel("filling ν (fitted)")
        if k == 0:
            ax.set_ylabel("sample bias (mV)")
        else:
            ax.tick_params(labelleft=False)
        axs.append(ax)
    ax = fig.add_subplot(gs[1, :])
    mis = np.array(r["misfit"]["data"]); lo, hi = np.array(r["misfit"]["null_lo"]), np.array(r["misfit"]["null_hi"])
    ax.fill_between(nu, lo, hi, color="#BDD6E8", step="mid", lw=0, label="95 % range if the theory were right (replicates)")
    out = mis > hi
    wbar = np.median(np.diff(nu)) * 0.7
    if (~out).any():
        ax.bar(nu[~out], mis[~out], width=wbar, color=GREY, label="within range")
    if out.any():
        ax.bar(nu[out], mis[out], width=wbar, color=ALARM, label="outside range")
    ax.set_xlim(nu[0] - 0.05, nu[-1] + 0.05)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("misfit, 1 − ρ²")
    ax.set_xlabel("filling ν (fitted)")
    ax.set_title(f"{SHORT[r['dataset'] + '/' + r['panel']]}: misfit is outside the replicates' range in "
                 f"{int(round(100 * r['misfit']['frac_outside']))} % of fillings")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.72), ncol=3, borderaxespad=0)
    fig.savefig(path)
    return fig


def fig_scores(M, R, path):
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.55), gridspec_kw=dict(wspace=0.85, width_ratios=[1, 1.2, 1.2]))
    ax = axs[0]
    rel = M["synthetic_validation"]["reliability"]
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=0.8)
    for b in rel:
        ax.scatter(b["stated"], b["observed"], s=8 + 2.2 * b["n"], color=FOCAL, alpha=0.85, edgecolor="white", lw=0.5, zorder=3)
    ax.set_xlim(-0.02, 1.04); ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("stated probability")
    ax.set_ylabel("observed share correct")
    nval = sum(b["n"] for b in rel)
    ax.set_title("Calibrated on fresh maps")

    ax = axs[1]
    P = R["panels"]
    names = [SHORT[p["dataset"] + "/" + p["panel"]] for p in P]
    y = np.arange(len(P))[::-1]
    for k, (key, col, mk, lab) in enumerate((("qmc_unstrained", GREY, "o", "CT-QMC, no strain"),
                                              ("qmc_strained", FOCAL, "s", "CT-QMC, 0.15 % strain"))):
        d = np.array([p["L_qmc"][key] - p["L_ipt_best"] for p in P])
        lo = np.array([p["qmc_bootstrap"][key]["lo"] for p in P]); hi = np.array([p["qmc_bootstrap"][key]["hi"] for p in P])
        yy = y + (0.15 if k == 0 else -0.15)
        ax.errorbar(d, yy, xerr=[d - lo, hi - d], fmt=mk, color=col, ms=4, lw=1, capsize=2, label=lab)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, names)
    ax.set_xlabel("log-evidence vs best IPT")
    ax.set_title("Which theory explains each map")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.3), ncol=1, borderaxespad=0)
    ax = axs[2]
    keys = (("data", INK, "data"), ("ipt", GREY, "best IPT"), ("qmc_unstrained", "#9AA1A8", "CT-QMC, no strain"),
            ("qmc_strained", FOCAL, "CT-QMC, strain"))
    w = 0.2
    for k, (key, col, lab) in enumerate(keys):
        v = []
        for p in P:
            pf = p["features"][key]["pinned_fraction"]
            vals = [x for x in (pf["hole"], pf["elec"]) if x is not None]
            v.append(100 * np.mean(vals) if vals else np.nan)
        ax.barh(y + (1.5 - k) * w, v, height=w, color=col, label=lab,
                hatch=None if key != "qmc_unstrained" else "///", edgecolor="white" if key != "qmc_unstrained" else GREY, lw=0.4)
    ax.set_yticks(y, names)
    ax.set_xlabel("fillings pinned at E$_F$ (%)")
    ax.set_title("Pinned windows: data vs theory")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.3), ncol=2, borderaxespad=0)
    fig.savefig(path)
    return fig


def main():
    style()
    M = json.load(open(ROOT / "submission" / "metrics.json"))
    R = json.load(open(ROOT / "results" / "real.json"))
    out = ROOT / "docs"
    f1 = fig_real(R, out / "fig_real.png")
    f2 = fig_scores(M, R, out / "fig_scores.png")
    return f1, f2


if __name__ == "__main__":
    main()
