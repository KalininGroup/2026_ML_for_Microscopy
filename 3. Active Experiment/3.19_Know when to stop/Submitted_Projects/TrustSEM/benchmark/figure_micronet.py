# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent / "results"
ESPEC = {"AsCast": ("#2a78d6", "o"), "Q980_0h_WC": ("#1baf7a", "s"), "Q980_9h_AC": ("#eda100", "^")}
fig, ax = plt.subplots(1, 2, figsize=(10, 5.4), sharex=True, sharey=True)
for a, ruta, titulo in zip(ax, ("figura/interno_base.csv", "micronet_m1/filas.csv"),
                           ("Current method: 14 hand-made features", "MicroNet (pretrained network)")):
    F = list(csv.DictReader((R / ruta).open()))
    a.plot([0, 75], [0, 75], color="0.55", ls="--", lw=1)
    for e, (c, m) in ESPEC.items():
        g = [f for f in F if f["specimen"] == e]
        a.scatter([100 * float(f["verdad"]) for f in g], [100 * float(f["fraction"]) for f in g], s=46, c=c, marker=m,
                  edgecolors="white", label=e, zorder=3)
    err = np.mean([float(f["error_pp"]) for f in F])
    a.set_title(f"{titulo}\nerror {err:.1f} pp (internal)", fontsize=10)
    a.set_xlim(0, 75); a.set_ylim(0, 75); a.set_aspect("equal"); a.grid(color="0.92", lw=0.6); a.set_axisbelow(True)
    a.set_xlabel("true carbide (%)")
    for l in ("top", "right"): a.spines[l].set_visible(False)
ax[0].set_ylabel("predicted (%)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
fig.suptitle("MicroNet moves the answer more, but not toward the truth")
fig.tight_layout(rect=(0, 0.07, 1, 0.97)); fig.savefig(R / "micronet_m1/pred_vs_real.png", dpi=140)
