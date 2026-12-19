"""Presentation version of the threshold ladder (data: ladder.json from ladder.py).
Horizontal layout: one group per case, one row per method (0 K kick bracket + midpoint), the experiment band behind
each group, and the most energy a 100 kV / 60 kV electron can give a C at rest as reference lines.
Usage: ladder_nice.py [video|paper]  -> ladder_nice_video.png (1920x1080) or ladder_nice_paper.pdf"""
import sys, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
HALO = [pe.withStroke(linewidth=3, foreground="#ffffff")]

MODE = sys.argv[1] if len(sys.argv) > 1 else "video"
INK, INK2, GRID, BAND, SURF = "#191919", "#666666", "#e6e6e6", "#d2d2d2", "#ffffff"
M = [("MACE-MP-0", "#257de0", "o"), ("MACE fine-tuned on DFT", "#f47230", "s"),
     ("GFN2-xTB", "#00b894", "D"), ("DFT (PBE)", "#6a4ce2", "^")]
CASES = ["Pristine C", "C next to Si, kicked toward the Si (+z)", "C next to Si, kicked away (−z)"]
TAKE = ["MACE-MP-0 2.4 eV too soft, DFT 2.4 eV too stiff", "DFT, fine-tune and xTB inside the band",
        "DFT, fine-tune and xTB inside the band"]
EMAX100, EMAX60 = 20.06, 11.6

rows = json.load(open("ladder.json"))["rows"]
get = lambda c, m: next((r for r in rows if r["case"] == c and r["method"] == m), None)

big = MODE == "video"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15 if big else 7.5})
fig, ax = plt.subplots(figsize=(12.8, 7.2) if big else (7.0, 4.3), dpi=150 if big else 100)
fig.subplots_adjust(left=0.21 if big else 0.25, right=0.97, top=0.84 if big else 0.86, bottom=0.11 if big else 0.12)
xl, xr = 10.8, 25.2
ROW, GAP, HEAD = 1.0, 0.9, 1.1
y, yticks, ylabels, groups = 0.0, [], [], []
for c in range(3):
    top = y; y += HEAD
    rows_y = []
    for name, col, mk in M:
        y += ROW; rows_y.append(y)
    groups.append((top, rows_y)); y += GAP
H = y

# region a 100 kV electron cannot reach for a C at rest
ax.add_patch(Rectangle((EMAX100, -0.5), xr - EMAX100, H + 0.5, color="#f4f4f4", lw=0, zorder=0))
for xv, lab in ((EMAX100, "max. energy to a C at rest, 100 kV"), (EMAX60, "max. at 60 kV")):
    ax.plot([xv, xv], [-0.6, H], color=INK2, lw=1.0, ls=(0, (2, 3)), zorder=1, clip_on=False)
    ax.text(xv, -0.75, lab, color=INK2, fontsize=(11 if big else 6.2), va="bottom", ha="center", clip_on=False)
ax.text(xr - 0.1, H - 0.2, "reachable only with\nthermal vibration", color=INK2, fontsize=(11 if big else 6.2), ha="right", va="bottom",
        style="italic")

for c, (top, rows_y) in enumerate(groups):
    ex = get(c, "Experiment")
    y0, y1 = rows_y[0] - 0.5, rows_y[-1] + 0.5
    ax.add_patch(Rectangle((ex["E_lo"], y0), max(ex["E_hi"] - ex["E_lo"], 0.18), y1 - y0, color=BAND, lw=0, zorder=1))
    ax.plot([ex["E_mid"]] * 2, [y0, y1], color=INK2, lw=1.2, ls="--", zorder=2)
    src = "Susi 2016, refitted" if c == 0 else "this movie, via MACE + $\\delta_\\mathrm{Si}$"
    ax.text(xl + 0.05, top + 0.55, CASES[c], fontsize=(16 if big else 8), fontweight="bold", color=INK, va="center", path_effects=HALO)
    ax.text(xl + 0.05, top + 0.55 + (0.62 if big else 0.6), (f"experiment {ex['E_mid']:.2f} eV ({ex['E_lo']:.2f}–{ex['E_hi']:.2f}, 95 %; {src})" if ex["E_hi"] - ex["E_lo"] < 0.5 else f"experiment {ex['E_mid']:.1f} eV ({ex['E_lo']:.1f}–{ex['E_hi']:.1f}, 95 %; {src})"),
            fontsize=(11 if big else 6.3), color=INK2, va="center", path_effects=HALO)
    ax.text(xr - 0.1, top + 0.55, TAKE[c], fontsize=(12 if big else 6.5), color=INK, ha="right", va="center", path_effects=HALO)
    for (name, col, mk), yy in zip(M, rows_y):
        r = get(c, name); yticks.append(yy); ylabels.append(name)
        if r is None: continue
        lo, hi = r["E_lo"], r["E_hi"]
        ax.plot([lo, hi], [yy, yy], color=col, lw=(7 if big else 4), solid_capstyle="round", zorder=3)
        ax.plot(r["E_mid"], yy, mk, color=col, ms=(13 if big else 7), mec=SURF, mew=(2 if big else 1.2), zorder=4)
        ax.text(hi + 0.25, yy, f"{lo:.1f}–{hi:.1f}", fontsize=(11.5 if big else 6.3), color=INK, va="center", ha="left", zorder=5, path_effects=HALO)

ax.set_xlim(xl, xr); ax.set_ylim(H, -0.6)
ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=(12.5 if big else 6.8), color=INK)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("displacement threshold $E_\\mathrm{d}$ (eV), 0 K kick molecular dynamics", color=INK)
ax.set_xticks(range(11, 26, 1)); ax.tick_params(axis="x", colors=INK2)
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#bdbdbd")
fig.text(0.015, 0.965 if big else 0.97, "Which model gets the Si–C breaking energy right?", fontsize=(22 if big else 10.5),
         fontweight="bold", color=INK, va="top")
fig.text(0.015, 0.905 if big else 0.915, "Energy a beam electron must give the C atom to break it out, from four atomistic methods, "
         "against experiment (grey band)", fontsize=(13 if big else 7), color=INK2, va="top")
fig.savefig("ladder_nice_video.png" if big else "ladder_nice_paper.pdf", facecolor=SURF)
print("ladder_nice_video.png" if big else "ladder_nice_paper.pdf")
