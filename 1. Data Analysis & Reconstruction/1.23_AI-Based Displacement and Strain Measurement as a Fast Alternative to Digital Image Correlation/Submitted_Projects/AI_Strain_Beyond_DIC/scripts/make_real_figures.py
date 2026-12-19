"""Figures for the real SEM pairs (needs results/real/*.npz from run_real.py)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic.plotstyle import CONF, DIV, SEQ, setup  # noqa: E402

setup()
FIG = ROOT / "results/figures"
rt = pd.read_csv(ROOT / "results/tables/real_runtime.csv")

for name in ["bmp_x2500", "tif_x1000"]:
    p = ROOT / f"results/real/{name}.npz"
    if not p.exists():
        continue
    z = np.load(p)
    ref, de = z["ref"], z["deff"]
    H, W = ref.shape
    xs, ys = z["xs"], z["ys"]
    ext_grid = [xs[0, 0] - 5, xs[0, -1] + 5, ys[-1, 0] + 5, ys[0, 0] - 5]
    ext_img = [0, W, H, 0]
    t_ai = rt[(rt.pair == name) & (rt.method == "RAFT + RefineNet")].time_ms.values[0]
    t_dic = rt[(rt.pair == name) & (rt.method.str.contains("CPU")) & (rt.method.str.contains("DIC"))].time_ms.values
    t_dic = t_dic[0] if len(t_dic) else np.nan
    ai_g = z["ai"][:, ys, xs].copy()
    roi_g = z["roi"][ys, xs]
    ai_mask = ~roi_g
    dic = z["dic"]
    # ---------- fields: DIC vs AI ----------
    quants = [("u (px)", dic[0], ai_g[0], 1), ("v (px)", dic[1], ai_g[1], 1),
              ("eps_xx (%)", z["strain_dic_exx"], z["strain_ai_exx"], 100),
              ("eps_yy (%)", z["strain_dic_eyy"], z["strain_ai_eyy"], 100),
              ("eps_xy (%)", z["strain_dic_exy"], z["strain_ai_exy"], 100),
              ("von Mises eq. strain (%)", z["strain_dic_evm"], z["strain_ai_evm"], 100)]
    fig, ax = plt.subplots(2, 6, figsize=(19, 5.6))
    for j, (lab, d, a, sc) in enumerate(quants):
        d, a = d * sc, np.where(ai_mask, np.nan, a * sc)
        if "Mises" in lab:
            lo, hi, cm = 0, np.nanpercentile(d, 98), SEQ
        elif "px" in lab:
            c = np.nanmedian(d); r = np.nanpercentile(np.abs(d - c), 99)
            lo, hi, cm = c - r, c + r, DIV
        else:
            r = np.nanpercentile(np.abs(d), 97)
            lo, hi, cm = -r, r, DIV
        for i, (fld, who) in enumerate([(d, "DIC (IC-GN)"), (a, "AI: RAFT + RefineNet x3")]):
            ax[i, j].imshow(ref, cmap="gray", extent=ext_img)
            im = ax[i, j].imshow(fld, cmap=cm, vmin=lo, vmax=hi, alpha=0.8, extent=ext_grid)
            ax[i, j].set_title(f"{who}\n{lab}", fontsize=8.5)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].grid(False)
            plt.colorbar(im, ax=ax[i, j], fraction=0.035)
    fig.suptitle(f"{name}: classical subset DIC (top) vs AI: RAFT + RefineNet x3 (bottom) - same grid, same strain operator; "
                 f"fiducial X masked", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / f"real_{name}_fields.png", dpi=130)
    plt.close(fig)

    # ---------- confidence + disagreement ----------
    conf = z["conf"]
    diff = np.sqrt(((ai_g - dic) ** 2).sum(0))
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    ax[0].imshow(de, cmap="gray"); ax[0].set_title("deformed image")
    ax[1].imshow(ref, cmap="gray", extent=ext_img)
    im = ax[1].imshow(conf, cmap=CONF, vmin=0, vmax=1, alpha=0.75, extent=ext_img)
    ax[1].set_title("AI confidence P(error < 0.1 px)\n(orange = do not trust)"); plt.colorbar(im, ax=ax[1], fraction=0.035)
    im = ax[2].imshow(diff, cmap=SEQ, vmin=0, vmax=0.3, extent=ext_grid); ax[2].set_title("|AI - DIC| (px) on the DIC grid"); plt.colorbar(im, ax=ax[2], fraction=0.035)
    im = ax[3].imshow(1 - z["dic_z"], cmap=SEQ, vmin=0, vmax=0.3, extent=ext_grid); ax[3].set_title("DIC's own quality: 1 - ZNCC"); plt.colorbar(im, ax=ax[3], fraction=0.035)
    for a_ in ax: a_.set_xticks([]); a_.set_yticks([]); a_.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / f"real_{name}_confidence.png", dpi=130)
    plt.close(fig)

    # ---------- AI dense outputs (full resolution) ----------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for j, k in enumerate([0, 1]):
        f = z["ai"][k]
        c = np.median(f); r = np.percentile(np.abs(f - c), 99)
        im = ax[j].imshow(f, cmap=DIV, vmin=c - r, vmax=c + r); ax[j].set_title(f"AI dense {'uv'[k]} (px), every pixel"); plt.colorbar(im, ax=ax[j], fraction=0.035)
    im = ax[2].imshow(np.sqrt(z["sig_a"] ** 2 + z["sig_e"] ** 2), cmap=SEQ, vmin=0, vmax=0.2)
    ax[2].set_title("predicted sigma (aleatoric + ensemble), px"); plt.colorbar(im, ax=ax[2], fraction=0.035)
    for a_ in ax: a_.set_xticks([]); a_.set_yticks([]); a_.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / f"real_{name}_dense.png", dpi=130)
    plt.close(fig)
print("real figures done")
