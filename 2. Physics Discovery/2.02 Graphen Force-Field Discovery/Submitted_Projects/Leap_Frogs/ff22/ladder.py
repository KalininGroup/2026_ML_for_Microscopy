"""Threshold ladder: displacement thresholds (eV) for pristine C and for the C next to 3-fold Si, from MACE-MP-0,
fine-tuned MACE, GFN2-xTB, DFT (CP2K PBE, spin-restricted) and experiment. Numbers from RESULTS.md (sections 7a,
DFT check, fine-tune, Joint fit v2, Robustness checks). -> ladder.png"""
import json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CASES = ["pristine C\n(+z)", "C next to Si\n(+z, toward Si)", "C next to Si\n(−z)"]
# (lo, hi) bracket; hi None = lower bound only (no event up to lo)
METHODS = [
    ("MACE-MP-0", "#257de0", "o", [(18.31, 18.75), (14.38, 14.82), (16.12, 16.56)]),
    ("MACE fine-tuned on DFT", "#f47230", "s", [(23.5, 24.0), (14.5, 15.0), (18.5, 19.0)]),
    ("GFN2-xTB", "#00b894", "D", [(21.5, 21.88), (14.5, 15.5), (18.5, 19.5)]),  # +z: none 14.5, rearranged 15.5/16.5 (17.5 timed out); −z: none 18.5, sputter 19.5 (rerun 27031932) and 20.5
    ("DFT (PBE)", "#6a4ce2", "^", [(23.19, 23.5), (15.43, 15.75), (18.80, 19.12)]),
]
# xTB Si-site lower bounds (none left: Curta array 27031515 finished)
XTB_LB = {}
for f, i in (("md_thr_gfn2_si_nb_p.json", 1), ("md_thr_gfn2_si_nb_m.json", 2)):
    if os.path.exists(f):
        lo, hi = json.load(open(f))["threshold"]; METHODS[2][3][i] = (lo, hi); XTB_LB.pop(i, None)
# experiment: pristine = Susi 2016 dose data refitted (20.95 [20.90, 21.01]; their value 21.14);
# C next to Si = MACE + δ_Si from the movie (effective 100 kV threshold, 20 % dose prior), δ shifts the whole MACE map
EXP = {0: (20.90, 21.01, 20.95, "Susi 2016 data, refitted"),
       1: (14.6 + 0.31, 14.6 + 3.29, 14.6 + 1.95, "this movie (MACE + δ_Si)"),
       2: (16.34 + 0.31, 16.34 + 3.29, 16.34 + 1.95, "this movie (MACE + δ_Si)")}

PAPER = __import__("os").environ.get("PAPER") == "1"  # PAPER=1: small version for the 2-page summary -> ladder_paper.pdf
if PAPER: plt.rcParams.update({"font.size": 7.5})
fig, ax = plt.subplots(figsize=(3.4, 2.6) if PAPER else (7.2, 4.4))
ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
for c, (lo, hi, mid, lab) in EXP.items():
    ax.add_patch(plt.Rectangle((c - 0.42, lo), 0.84, hi - lo, color="#d9d9d9", lw=0, zorder=0))
    ax.plot([c - 0.42, c + 0.42], [mid, mid], color=ink2, lw=1.2, ls="--", zorder=1)
off = [-0.27, -0.09, 0.09, 0.27]
for (name, col, mk, vals), dx in zip(METHODS, off):
    for c, v in enumerate(vals):
        if v is None:
            if c in XTB_LB and name.startswith("GFN2"):
                y = XTB_LB[c]; ax.annotate("", (c + dx, y + 1.0), (c + dx, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
                ax.plot(c + dx, y, mk, color=col, ms=8, mfc="white", mew=2, zorder=3)
            continue
        lo, hi = v; m = 0.5 * (lo + hi)
        ax.plot([c + dx, c + dx], [lo, hi], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(c + dx, m, mk, color=col, ms=6 if PAPER else 8, mec="white", mew=1.0 if PAPER else 1.5, zorder=3, label=name if c == 0 else None)
if XTB_LB: ax.plot([], [], "D", color=METHODS[2][1], ms=8, mfc="white", mew=2, label="GFN2-xTB, no event yet (lower bound)")
ax.add_patch(plt.Rectangle((0, 0), 0, 0, color="#d9d9d9", label="experiment, 95 % (pristine: Susi 2016 refit;\nSi site: this movie via MACE + $\\delta_\\mathrm{Si}$)"))
ax.set_xticks(range(3)); ax.set_xticklabels(CASES, fontsize=6.8 if PAPER else 9, color=ink)
ax.set_xlim(-0.55, 2.7); ax.set_ylim(13.5, 25)
ax.set_ylabel("displacement threshold (eV)", color=ink)
ax.yaxis.grid(True, color=grid, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
ax.tick_params(colors=ink2)
ax.legend(fontsize=5.6 if PAPER else 7.5, frameon=False, loc="upper right", ncol=1)
ax.set_title("MACE-MP-0 too soft; DFT too stiff for pristine C" if PAPER else "MACE-MP-0 is too soft; DFT overshoots pristine C; the movie sits in between", fontsize=7.5 if PAPER else 9.5, color=ink, loc="left")
fig.tight_layout()
if PAPER: fig.savefig("ladder_paper.pdf"); print("ladder_paper.pdf"); raise SystemExit(0)
fig.savefig("ladder.png", dpi=170); fig.savefig("ladder.pdf")
print("ladder.png")

# same numbers as JSON for the dashboard (dashboard_export.py reads ladder.json)
rows = []
for name, col, mk, vals in METHODS:
    for c, v in enumerate(vals):
        if v is None:
            if c in XTB_LB and name.startswith("GFN2"):
                rows.append(dict(method=name, case=c, E_lo=XTB_LB[c], E_hi=None, E_mid=XTB_LB[c], bound=True))
            continue
        rows.append(dict(method=name, case=c, E_lo=v[0], E_hi=v[1], E_mid=round(0.5 * (v[0] + v[1]), 3), bound=False))
for c, (lo, hi, mid, lab) in EXP.items():
    rows.append(dict(method="Experiment", case=c, E_lo=round(lo, 3), E_hi=round(hi, 3), E_mid=round(mid, 3), bound=False, note=lab))
json.dump(dict(cases=[s.replace("\n", " ") for s in CASES], rows=rows), open("ladder.json", "w"), indent=1)
print("ladder.json", len(rows), "rows")
