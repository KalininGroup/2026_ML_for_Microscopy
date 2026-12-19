"""Plot of dft_excite_scan.py: energy to pull the kicked C out of the sheet (static, rest frozen) in the ground state,
with two electrons removed and with hot electrons, for pristine C and the C next to Si. -> excite_scan.png, excite_scan.json"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ST = [("gs", "ground state (500 K)", "#1f1f1f", "-"), ("cat2", "2 electrons removed", "#257de0", "--"),
      ("hot5k", "hot electrons 5000 K", "#f47230", "-"), ("hot10k", "hot electrons 10 000 K", "#c0392b", "-")]
PAPER = __import__("os").environ.get("PAPER") == "1"  # PAPER=1: small version for the 2-page summary
if PAPER: plt.rcParams.update({"font.size": 7.5})
fig, axs = plt.subplots(1, 2, figsize=(4.4, 2.6) if PAPER else (7.2, 3.3), sharey=True); out = {}
for ax, (case, title) in zip(axs, [("pristine", "pristine C"), ("si_nb", "C next to 3-fold Si")]):
    for st, lab, col, ls in ST:
        d = json.load(open(f"dft_out/excite_{case}_{st}.json")); r = d["rows"]
        x = [q["d"] for q in r]; y = [q["dE"] for q in r]
        ax.plot(x, y, ls, color=col, marker="o", ms=3.5, lw=1.8, label=lab); out[f"{case}_{st}"] = dict(d=x, dE=y)
    ax.set_title(title, fontsize=7.5 if PAPER else 9.5, loc="left"); ax.set_xlabel("pull-out d (Å)" if PAPER else "C pulled out along z, d (Å)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("energy above start (eV)")
if PAPER: [a.plot([], []) for a in axs]; axs[1].legend(fontsize=5.6 if PAPER else 7.5, frameon=False, loc="lower right")
fig.suptitle("Excitation lowers the escape energy" if PAPER else "Static CP2K PBE scan: excitation lowers the escape energy (delocalised holes: little)", fontsize=7.5 if PAPER else 9.5, x=0.01, ha="left")
fig.tight_layout(); fig.savefig("excite_scan_paper.pdf" if PAPER else "excite_scan.png", dpi=170)
gs = {c: out[f"{c}_gs"]["dE"][-1] for c in ("pristine", "si_nb")}
summary = {k: dict(dE_6A=v["dE"][-1], change_vs_gs=v["dE"][-1] - gs[k.split("_")[0] if k.startswith("pristine") else "si_nb"]) for k, v in out.items()}
json.dump(dict(curves=out, summary=summary), open("excite_scan.json", "w"), indent=1)
for k, v in summary.items(): print(f"{k:16s} escape(6 Å) {v['dE_6A']:6.2f} eV, change {v['change_vs_gs']:+.2f}")
