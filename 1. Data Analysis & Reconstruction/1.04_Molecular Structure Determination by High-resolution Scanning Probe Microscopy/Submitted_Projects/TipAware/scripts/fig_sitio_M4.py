"""Figure of the site of molecule 4: ZNCC difference of each group R against R = H, with its spread over heights.

Usage: python scripts/fig_sitio_M4.py
Input: results/tables/p4_aplicacion_M4_sitio_dif_vs_H.csv (from scripts/p4_aplicacion_sitio.py, pose fitted on all 11 slices).
Output: results/figures/nb02_sitio_M4.png (Spanish, notebook 02) and nb02_sitio_M4_en.png (English, slides).

Bars: mean of (ZNCC_R − ZNCC_H) over the 11 slices of the stack. Error bars: standard deviation between slices
(spread, not standard error: slices of one stack are not independent, so sd/√11 would be optimistic).
Number above each bar: slices in which the group beats H. Simulation amplitude: the instrument's
(1.25 Å peak to peak in ppafm).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402

AMP = 1.25
YLIM = (-0.13, 0.045)
YCOUNT = 0.058   # fila de recuentos, por encima del área de datos
TXT = {
    "es": dict(face="cara «{}», amplitud {} Å", y="ZNCC(R) − ZNCC(H) en el sitio\nmedia ± sd sobre 11 cortes",
               off="{:+.2f} ± {:.2f}\n(fuera de escala)", note="número: cortes (de 11) en que R supera a H",
               out="nb02_sitio_M4.png", amp="1,25"),
    "en": dict(face="face “{}”, amplitude {} Å", y="ZNCC(R) − ZNCC(H) at the site\nmean ± SD over 11 heights",
               off="{:+.2f} ± {:.2f}\n(off scale)".replace("-", "−"), note="number: heights (of 11) where R beats H",
               out="nb02_sitio_M4_en.png", amp="1.25"),
}
FACE_EN = {"abajo": "down", "arriba": "up"}


def main():
    plots.slide_style(10)
    groups = yaml.safe_load(open(ROOT / "configs/validacion.yaml"))["biblioteca_R"][1:]   # sin H
    d = pd.read_csv(ROOT / "results/tables/p4_aplicacion_M4_sitio_dif_vs_H.csv")
    d = d[d.amplitud_A == AMP]
    for lang, t in TXT.items():
        fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
        for ax, face in zip(axs, ["abajo", "arriba"]):
            v = d[d.cara == face].set_index("grupo").reindex(groups)
            x = range(len(groups))
            col = [plots.S_BLUE for g in groups]
            ax.bar(x, v.dif_media.clip(lower=YLIM[0]), color=col, width=0.7)
            ax.errorbar(x, v.dif_media.clip(lower=YLIM[0]), yerr=v.dif_sd.where(v.dif_media > YLIM[0]),
                        fmt="none", ecolor=plots.S_TEXT, elinewidth=1.1, capsize=2.5)
            ax.axhline(0, color="#333333", lw=0.8)
            for i, g in enumerate(groups):
                m, s, k = v.loc[g, ["dif_media", "dif_sd", "cortes_a_favor"]]
                if m <= YLIM[0]:
                    ax.text(i, YLIM[0] + 0.012, t["off"].format(m, s), ha="center", va="bottom", fontsize=7,
                            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
                ax.text(i, YCOUNT, f"{int(k)}", ha="center", va="center", fontsize=8.5, color=plots.S_TEXT2, clip_on=False)
            ax.set_xticks(list(x), [{"CH3": "CH$_3$", "C2H5": "C$_2$H$_5$", "NH2": "NH$_2$", "OCH3": "OCH$_3$"}.get(g, g) for g in groups], rotation=45, ha="right")
            ax.set_ylim(*YLIM); ax.grid(axis="x", visible=False)
            ax.set_title(t["face"].format(face if lang == "es" else FACE_EN[face], t["amp"]), pad=24)
        axs[0].set_ylabel(t["y"])
        fig.text(0.99, 0.01, t["note"], ha="right", va="bottom", fontsize=7, color="#555555")
        fig.tight_layout()
        fig.savefig(ROOT / "results/figures" / t["out"], dpi=200)
        plt.close(fig)
        print("escrita", t["out"])


if __name__ == "__main__":
    main()
