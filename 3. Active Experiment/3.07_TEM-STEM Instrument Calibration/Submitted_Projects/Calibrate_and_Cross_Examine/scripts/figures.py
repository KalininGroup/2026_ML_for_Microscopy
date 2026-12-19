"""Draws the figures in docs/ from results/ (and, for the first, from the twin itself).

    python scripts/figures.py
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES, DOCS = ROOT / "results", ROOT / "docs"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
NAMES = {"CsUnc": "Cs", "Cc": "Cc", "dE": "dE", "convTEM": "convTEM", "magCal": "magCal", "camLCal": "camLCal", "ellip": "ellip",
         "ellipAng": "ellipAng", "sourceSize": "sourceSize", "scanAspect": "scanAspect", "scanShear": "scanShear"}


def fig_fit():
    from calib37 import twin as T
    data = T.load_mystery()
    prof = {**T.base_profile(), **json.loads((RES / "mystery-A.profile.json").read_text())}
    fit = json.loads((RES / "mystery-A.fit.json").read_text())
    tem = T.sim_tem(prof)[2]
    dif = T.sim_diffraction(prof)
    stm = T.sim_stem(prof)
    cols = [("TEM, defocus −90 nm", data["series"][2], tem, fit["tem"]["deviance_per_px"], None),
            ("Diffraction, gold (log scale, centre)", data["diffraction"], dif, fit["diffraction"]["deviance_per_px"], (48, 208)),
            ("HAADF-STEM, SrTiO$_3$ [001]", data["stem"], stm, fit["stem"]["deviance_per_px"], None)]
    fig, ax = plt.subplots(3, 3, figsize=(7.2, 7.0))
    for j, (title, d, s, dev, crop) in enumerate(cols):
        lam = s / s.mean() * d.mean()
        res = (d - lam) / np.sqrt(np.clip(lam, 1, None))
        if crop:
            a, b = crop
            d, lam, res = d[a:b, a:b], lam[a:b, a:b], res[a:b, a:b]
        show = (lambda x: np.log10(1 + x)) if crop else (lambda x: x)
        lo, hi = np.percentile(show(d), [0.5, 99.5])
        ax[0, j].imshow(show(d), cmap="gray", vmin=lo, vmax=hi)
        ax[1, j].imshow(show(lam), cmap="gray", vmin=lo, vmax=hi)
        im = ax[2, j].imshow(res, cmap="RdBu_r", vmin=-4, vmax=4)
        ax[0, j].set_title(title)
        ax[2, j].set_xlabel(f"residual sd {res.std():.3f}\ndeviance per pixel {dev:.3f}")
        for i in range(3):
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for sp in ax[i, j].spines.values():
                sp.set_visible(False)
    ax[0, 0].set_ylabel("mystery-A data")
    ax[1, 0].set_ylabel("TEM-view with the fitted profile")
    ax[2, 0].set_ylabel("(data − fit) / √fit")
    cb = fig.colorbar(im, ax=ax[2, :], shrink=0.8, pad=0.02)
    cb.set_label("standard deviations of Poisson noise")
    fig.savefig(DOCS / "fit.png", bbox_inches="tight")
    plt.close(fig)


def fig_identifiability():
    from calib37 import estimate as E
    fit = json.loads((RES / "mystery-A.fit.json").read_text())
    chk = json.loads((RES / "checks.json").read_text())
    prof = json.loads((RES / "mystery-A.profile.json").read_text())
    D, sd = fit["tem"]["focal_spread_A"], fit["sd"]["focal_spread_A"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    a = ax[0]
    dEs = np.linspace(0.3, 1.2, 400)
    Ccs = np.array([D / E.focal_spread(1.0, e) for e in dEs])
    a.add_patch(plt.Rectangle((0.3, 1.0), 0.9, 2.0, fill=False, ls="--", lw=0.8, color="0.5"))
    a.text(1.19, 2.97, "allowed ranges", ha="right", va="top", color="0.4", fontsize=7)
    for f in (0.8, 0.9, 1.1, 1.2):
        a.plot(dEs, Ccs * f, color="0.8", lw=0.6)
    a.plot(dEs, Ccs, color="k", lw=1.8, label=f"focal spread {D:.2f} ± {sd:.2f} Å:\nthe same images all along it")
    pts = chk["cc_de"]["ridge"]
    a.plot([p["dE"] for p in pts], [p["Cc"] for p in pts], "o", ms=4, mfc="white", mec="k", label="checked: deviance identical\nto 17 digits")
    a.plot(prof["dE"], prof["Cc"], "s", ms=6, color="#c0392b", label="submitted: best expected score")
    a.set_xlim(0.25, 1.25); a.set_ylim(0.9, 3.1)
    a.set_xlabel("energy spread dE (eV)"); a.set_ylabel("chromatic aberration Cc (mm)")
    a.set_title("Cc and dE: only their focal spread is in the data")
    a.legend(loc="upper right", frameon=False, bbox_to_anchor=(1.0, 0.92), fontsize=6.5)
    a.text(0.31, 1.03, "grey: ±10 % and ±20 % focal spread", color="0.5", fontsize=6.5)
    b = ax[1]
    vis = chk["visibility"]["chi2_one_tolerance"]
    keys = list(NAMES)
    blocks = ["tem", "diffraction", "stem"]
    M = np.array([[vis[k][bl] for bl in blocks] for k in keys])
    L = np.log10(np.clip(M, 1e-3, None))
    im = b.imshow(np.where(M > 0, L, np.nan), cmap="Greys", vmin=0, vmax=7, aspect="auto")
    for i in range(len(keys)):
        for j in range(3):
            v = M[i, j]
            txt = "–" if v == 0 else (f"{v:.0e}".replace("e+0", "e").replace("e+", "e") if v >= 1000 else f"{v:.0f}")
            b.text(j, i, txt, ha="center", va="center", fontsize=6.5, color="white" if v > 0 and L[i, j] > 4.5 else "black")
    b.set_xticks(range(3)); b.set_xticklabels(["TEM focal series", "diffraction", "HAADF-STEM"])
    b.set_yticks(range(len(keys))); b.set_yticklabels([NAMES[k] for k in keys])
    b.set_title("χ² of a one-tolerance change in each acquisition")
    for sp in b.spines.values():
        sp.set_visible(False)
    b.tick_params(length=0)
    cos = chk["visibility"]["cos_tem_change_Cc_vs_dE"]
    b.set_xlabel(f"Cc and dE change the TEM images in the same direction (cosine {cos:.6f})")
    fig.tight_layout()
    fig.savefig(DOCS / "identifiability.png", bbox_inches="tight")
    plt.close(fig)


def synthetic_rows(version):
    """The paired synthetic tests: the same instruments (seeds 11 and 23) fitted by the first version of the pipeline and
    by the final one, which adds the joint magnification step and a fresh TEM-view process per magnification."""
    files = {"v1": ["synthetic_v1_c.json", "synthetic_v1_d.json"], "v2": ["synthetic_c2.json", "synthetic_d2.json"]}[version]
    rows = []
    for f in files:
        if (RES / f).exists():
            rows += json.loads((RES / f).read_text())
    return rows


def fig_synthetic():
    v1, v2 = synthetic_rows("v1"), synthetic_rows("v2")
    n = min(len(v1), len(v2))
    keys = list(NAMES)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    rng = np.random.default_rng(0)
    for i, k in enumerate(keys + ["total"]):
        for rows, dx, mfc, lab in ((v1[:n], -0.17, "white", "first version"), (v2[:n], 0.17, "k", "final version")):
            y = [r["score"]["total"] if k == "total" else r["score"]["per_parameter"][k] for r in rows]
            x = i + dx + rng.uniform(-0.06, 0.06, len(y))
            ax.plot(x, y, "o", ms=3.3, mfc=mfc, mec="k", mew=0.7, label=lab if i == 0 else None)
            ax.plot([i + dx - 0.13, i + dx + 0.13], [np.median(y)] * 2, color="#c0392b", lw=1.5)
    ax.set_xticks(range(len(keys) + 1)); ax.set_xticklabels([NAMES[k] for k in keys] + ["mean of all 11"], rotation=30, ha="right")
    ax.set_ylim(-3, 104); ax.set_ylabel("challenge score (100 = exact)")
    ax.axvline(len(keys) - 0.5, color="0.8", lw=0.8)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.62, 0.42), ncol=1)
    ax.set_title(f"The same {n} synthetic instruments, drawn at random from the allowed ranges, fitted twice (red: median).\n"
                 "Cc and dE are a lottery: only their focal spread is in the data", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(DOCS / "synthetic.png", bbox_inches="tight")
    plt.close(fig)


def fig_cache():
    d = json.loads((RES / "cache_demo.json").read_text())
    x = np.array(d["offsets"]) * 1e4
    one, fresh = np.array(d["one_process"]), np.array(d["fresh_process"])
    m = min(one.min(), fresh.min())
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(x, fresh - m, "-o", color="k", ms=3, lw=1.2, label="a fresh TEM-view process for every value")
    ax.step(x, one - m, where="post", color="#c0392b", lw=1.4, ls="--", label="one long-lived process, sweeping upwards")
    ax.plot(x, one - m, "s", color="#c0392b", ms=2.6)
    ax.axvline(0, color="0.5", lw=0.8, ls=":")
    ax.text(0.08, ax.get_ylim()[1] * 0.42, "true\nvalue", fontsize=6.5, color="0.35")
    ax.set_xlabel("magCal minus its true value (× 10⁻⁴)")
    ax.set_ylabel("TEM deviance above its minimum")
    ax.set_title("The same five TEM images, simulated at the same settings, in two ways", fontsize=8)
    ax.legend(frameon=False, loc="upper center", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(DOCS / "cache.png", bbox_inches="tight")
    plt.close(fig)


def fig_crossexam():
    from calib37 import run as R
    cx = json.loads((RES / "crossexam.json").read_text())
    keys = [k for k in NAMES if k not in ("Cc", "dE")]
    tol = R.SCORE.TOL
    shift = [cx["rows"][k]["shift"] / tol[k] for k in keys]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    y = np.arange(len(keys))[::-1]
    ax.barh(y, shift, color=["#c0392b" if abs(s) > 1 else "0.55" for s in shift], height=0.6)
    ax.axvline(0, color="k", lw=0.8)
    for s in (-1, 1):
        ax.axvline(s, color="0.6", lw=0.8, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([NAMES[k] for k in keys])
    ax.set_xlabel("shift of the calibrated value, in units of the challenge's tolerance (dashed: one tolerance)")
    D = cx["rows"]["focal_spread_A"]
    ax.set_title(f"A microscope with the six physics fixes, calibrated with TEM-view as shipped: focal spread {D['fitted'] / D['truth']:.1f} times too large")
    unit = {"CsUnc": " mm", "convTEM": " mrad", "sourceSize": " Å", "ellipAng": "°", "scanShear": "°"}
    for yi, s, k in zip(y, shift, keys):
        ax.text(s + (0.08 if s >= 0 else -0.08), yi, f"{cx['rows'][k]['shift']:+.2g}{unit.get(k, '')}", va="center", ha="left" if s >= 0 else "right", fontsize=6.5)
    lim = max(2.5, max(abs(s) for s in shift) * 1.25)
    ax.set_xlim(-lim, lim)
    fig.tight_layout()
    fig.savefig(DOCS / "crossexam.png", bbox_inches="tight")
    plt.close(fig)


def fig_trackb():
    from calib37 import trackb as B
    tb = json.loads((RES / "trackb.json").read_text())
    tw = json.loads((RES / "trackb_twin.json").read_text())
    stack, coords = B.load()
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1, 1], hspace=0.45, wspace=0.5)
    a = fig.add_subplot(gs[0, 0])
    px = tw["pixel_A_real"]
    img = stack[0]
    a.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.8))
    si = coords[0][coords[0][:, 2] == 1]
    a.plot(si[:, 1], si[:, 0], "o", mfc="none", mec="#c0392b", ms=6, mew=0.9)
    bar = 20 / px  # 2 nm
    a.plot([20, 20 + bar], [490, 490], color="white", lw=2.5)
    a.text(20 + bar / 2, 478, "2 nm", color="white", ha="center", fontsize=7)
    a.set_xticks([]); a.set_yticks([])
    a.set_title(f"Real frame 1 of 50, Si circled\n{px:.4f} Å/px: an {px * 512 / 10:.1f} nm field", fontsize=7.5)
    for sp in a.spines.values():
        sp.set_visible(False)
    b = fig.add_subplot(gs[0, 1:])
    fr = [r for r in tb["per_frame"] if r["bond_rms_A"] < 0.2]
    f_idx = [r["frame"] + 1 for r in fr]
    asp = np.array([r["scanAspect"] for r in fr])
    sh = np.array([r["scanShear"] for r in fr])
    b.plot(f_idx, asp, "o-", ms=3, color="k", lw=0.8, label="scan aspect")
    b.axhspan(asp.mean() - 0.005, asp.mean() + 0.005, color="0.85", lw=0, label="± the challenge's tolerance (0.005)")
    b.set_xlabel("frame (33.5 s each)"); b.set_ylabel("scan aspect (y / x pixel)")
    b2 = b.twinx()
    b2.plot(f_idx, sh, "s--", ms=3, color="#2b59c3", lw=0.8, label="scan shear")
    b2.set_ylabel("scan shear (°)", color="#2b59c3")
    b2.tick_params(axis="y", colors="#2b59c3")
    b2.spines["right"].set_visible(True)
    b.set_title(f"Scan geometry frame by frame: aspect {asp.mean():.4f} ± {asp.std(ddof=1):.4f}, shear {sh.mean():+.2f} ± {sh.std(ddof=1):.2f}°", fontsize=7.5)
    h1, l1 = b.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="lower left", frameon=False, fontsize=6.5)
    rows = tw["twin"]
    for k, (key, title, ylab) in enumerate([("fwhm_A", "Width of a carbon column", "FWHM (Å)"),
                                             ("z_exponent_integrated", "Si over C brightness, as Z$^n$", "exponent n")]):
        c = fig.add_subplot(gs[1, k if k == 0 else 1])
        if key == "fwhm_A":
            m, s = tw["real_fwhm_A"]["mean"], tw["real_fwhm_A"]["sd"]
        else:
            m, s = tw["real_z_exponent_integrated"]["mean"], tw["real_z_exponent_integrated"]["sd"]
        c.axhspan(m - s, m + s, color="#f2c4bd", lw=0)
        c.axhline(m, color="#c0392b", lw=1.2, label="real (± sd over frames)")
        for name, st in (("probe matched", "-"), ("detector matched", "--")):
            rs = [r for r in rows if r["stand_in"] == name]
            c.plot([r["sourceSize"] for r in rs], [r[key] for r in rs], "o" + st, ms=3, color="k", lw=1, label=f"twin, {name}")
        c.set_xlabel("TEM-view source size (Å)"); c.set_ylabel(ylab)
        c.set_title(title, fontsize=7.5)
        if k == 0:
            c.legend(frameon=False, fontsize=5.8, loc="upper left", bbox_to_anchor=(0.0, 1.02))
    d = fig.add_subplot(gs[1, 2])
    d.axis("off")
    d.text(0, 1, "What TEM-view cannot reproduce\n\n"
                 "• 100 kV: it offers 80, 200 and 300 kV\n  only (stand-ins at 80 kV, probe or\n  detector scaled by the wavelength)\n"
                 "• the detector: its HAADF inner angle\n  is always 3 × the convergence angle\n"
                 f"• sharpness: even with no source size\n  its columns are {min(tw['sharpest_twin_fwhm_A'].values()):.2f} Å wide;\n  the real ones are {tw['real_fwhm_A']['mean']:.2f} Å\n"
                 f"• Si is too bright: n ≈ {min(r['z_exponent_integrated'] for r in rows):.2f}, real {tw['real_z_exponent_integrated']['mean']:.2f}\n"
                 "• the scan geometry changes from\n  frame to frame; a profile holds one",
           va="top", fontsize=6.8, family="sans-serif")
    fig.savefig(DOCS / "trackb.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    which = sys.argv[1:] or ["fit", "identifiability", "synthetic", "cache", "crossexam", "trackb"]
    for w in which:
        globals()[f"fig_{w}"]()
        print("drew", w)
