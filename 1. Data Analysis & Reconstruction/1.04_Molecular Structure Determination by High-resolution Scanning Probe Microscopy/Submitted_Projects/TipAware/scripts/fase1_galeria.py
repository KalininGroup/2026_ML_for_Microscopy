"""Phase 1: quick-look gallery. READ-ONLY on data/raw.

Usage: python scripts/fase1_galeria.py [configs/fase1.yaml]
Per molecule it writes:
  <mol>_canales.png : rows = scans, columns = channels (config `canales_galeria`).
  <mol>_df_pila.png : only the Δf of constant-height scans (z_servo_CP = 0), in scan order.
Grey scale clipped to the `percentiles_contraste` percentiles of each image (display only).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from afmstruct.io import read_gxsm  # noqa: E402

ROOT = Path(__file__).parents[1]
CFG = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs/fase1.yaml"))
TAG = "scripts/fase1_galeria.py · configs/fase1.yaml · contraste p{}–p{} por imagen".format(*CFG["percentiles_contraste"])


def show(ax, path, extent_from=None):
    im = read_gxsm(path)
    lo, hi = np.percentile(im.data, CFG["percentiles_contraste"])
    ax.imshow(im.data, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1e-9, origin="upper", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    return im


def one(mol):
    inv = pd.read_csv(ROOT / CFG["inventario_csv"])
    inv = inv[(inv.molecula == mol) & inv.subcarpeta.isna()]
    base = ROOT / CFG["raw_root"] / mol
    out = ROOT / CFG["galeria_dir"]; out.mkdir(parents=True, exist_ok=True)
    chans = CFG["canales_galeria"]
    scans = sorted(inv.scan.unique())
    fig, axs = plt.subplots(len(scans), len(chans), figsize=(2.0 * len(chans), 2.15 * len(scans)), squeeze=False)
    for i, sc in enumerate(scans):
        s = inv[inv.scan == sc]
        for j, ch in enumerate(chans):
            ax = axs[i, j]
            r = s[s.canal == ch]
            if not len(r):
                ax.axis("off"); continue
            r = r.iloc[0]
            show(ax, base / r.archivo)
            ax.set_title(f"{ch.split('-')[-1]} [{r.unidad}] {r.dato_p01:.3g}…{r.dato_p99:.3g}", fontsize=6, pad=2)
            if j == 0 or not axs[i, 0].get_ylabel():
                modo = "alt. cte." if r.z_servo_CP == 0 else "realim."
                axs[i, 0].set_ylabel(f"#{sc}\nzsp {r.z_setpoint_A:.2f} Å\n{r.bias_V:g} V · {r.range_x_A:.0f} Å\n{modo}", fontsize=6)
                axs[i, 0].axis("on"); axs[i, 0].set_xticks([]); axs[i, 0].set_yticks([])
    fig.suptitle(f"{mol}: todos los barridos y canales · {TAG}", fontsize=7, y=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / f"{mol}_canales.png", dpi=CFG["dpi"]); plt.close(fig)

    f = inv[(inv.canal == "Xp-McBSP-Freq") & (inv.z_servo_CP == 0)].sort_values("scan")
    if len(f):
        n = len(f); nc = min(8, n); nr = int(np.ceil(n / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(2.2 * nc, 2.4 * nr), squeeze=False)
        for ax in axs.ravel(): ax.axis("off")
        for ax, (_, r) in zip(axs.ravel(), f.iterrows()):
            ax.axis("on"); show(ax, base / r.archivo)
            ax.set_title(f"#{r.scan} zsp {r.z_setpoint_A:.2f} Å\nΔf {r.dato_p01:.1f}…{r.dato_p99:.1f} Hz", fontsize=7, pad=2)
        fig.suptitle(f"{mol}: Δf a altura constante, en orden de barrido · {TAG}", fontsize=7, y=1.0)
        fig.tight_layout(pad=0.3)
        fig.savefig(out / f"{mol}_df_pila.png", dpi=CFG["dpi"] + 20); plt.close(fig)
    return mol, len(scans), len(f)


if __name__ == "__main__":
    mols = sorted(p.name for p in (ROOT / CFG["raw_root"]).iterdir() if p.is_dir())
    with Pool(min(len(mols), CFG["n_procesos"])) as p:
        for r in p.imap_unordered(one, mols):
            print(*r, flush=True)
