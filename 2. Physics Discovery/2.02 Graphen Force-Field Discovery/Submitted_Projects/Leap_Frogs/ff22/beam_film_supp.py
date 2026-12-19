"""Supplementary figure for the simulated movie: (a) atoms in the region against the frame number, movie against the
simulation with and without impacts on hole-edge C (each repeat one line); (b) Si jump rate (1.1-2.9 A) per Si and
frame for embedded 3-fold Si, hole-edge Si and all Si, with the track-bootstrap 95 % intervals of beam_film_check.py.
First 25 frames. Reads beam_film/*.extxyz, beam_film_check_nf25.json, beam_film_edge_check.json
(run `NF=25 python beam_film_check.py` and `RUN=edge NF=25 python beam_film_check.py` first).
-> beam_film_supp.png. Usage (from ff22/): python beam_film_supp.py"""
import glob, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read

NF = 25
INK, BLUE, ORANGE, GREY = "#191919", "#257de0", "#f47230", "#666666"
no, ed = json.load(open("beam_film_check_nf25.json")), json.load(open("beam_film_edge_check.json"))
natoms = lambda pat: [[len(a) for a in read(f, ":")][:NF + 1] for f in sorted(glob.glob(pat))]
n_no, n_ed = natoms("beam_film/beam_md_v2_film_s*.extxyz"), natoms("beam_film/beam_md_v2_film_edge_s*.extxyz")
fat = np.array(ed["movie_same_region"]["n_found_atoms_per_frame"][:NF + 1]); t = np.arange(len(fat))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.labelcolor": INK})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw=dict(width_ratios=[1.15, 1]))

for k, x in enumerate(n_no): a.plot(range(1, len(x) + 1), x, color=BLUE, lw=1.6, label="simulation, impacts next to Si only" if k == 0 else None)
for k, x in enumerate(n_ed): a.plot(range(1, len(x) + 1), x, color=ORANGE, lw=1.6, label="simulation, also impacts on hole-edge C" if k == 0 else None)
a.plot(t + 1, fat, "o", color=INK, ms=4.5, label="movie, atoms found in the region")
p = np.polyfit(t, fat, 1); a.plot(t + 1, np.polyval(p, t), color=INK, lw=1, ls="--", label=f"movie, straight-line fit ({-p[0]:.1f} atoms per frame)")
a.set_xlabel("frame"); a.set_ylabel("atoms in the region"); a.set_xlim(0.5, NF + 1.5); a.grid(axis="y", color="#e6e6e6", lw=0.6)
a.legend(frameon=False, fontsize=7.5, loc="lower left"); a.set_title("(a) loss of atoms", loc="left", fontsize=9.5)

groups = [("embedded_3fold", "Si in intact lattice"), ("hole_edge_and_other", "Si at hole edges"), ("all_si", "all Si")]
series = [("movie", ed["movie_same_region"], INK, "o"), ("simulation, impacts next to Si only", no["simulation"], BLUE, "s"),
          ("simulation, also impacts on hole-edge C", ed["simulation"], ORANGE, "D")]
for j, (name, d, c, m) in enumerate(series):
    for i, (key, _) in enumerate(groups):
        r = d[key]; x = i + (j - 1) * 0.22; lo, hi = r["jump_ci95_tracks"]
        b.plot([x, x], [lo, hi], color=c, lw=2, solid_capstyle="round")
        b.plot(x, r["jump_1p1_2p9"], m, color=c, ms=6.5, mec="white", mew=1, label=name if i == 0 else None)
        b.annotate(f"n={r['n']}", (x, hi), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5, color=GREY)
b.set_xticks(range(3)); b.set_xticklabels([g[1] for g in groups]); b.set_ylim(0, 0.40); b.set_xlim(-0.5, 2.5)
b.set_ylabel("jumps per Si per frame"); b.grid(axis="y", color="#e6e6e6", lw=0.6); b.tick_params(axis="x", colors=INK, length=0)
b.legend(frameon=False, fontsize=7.5, loc="upper left"); b.set_title("(b) Si jumps (1.1–2.9 Å), 95 % intervals", loc="left", fontsize=9.5)
fig.tight_layout(); fig.savefig("beam_film_supp.png", dpi=200)
print("frames per repeat: no edge", [len(x) - 1 for x in n_no], "edge", [len(x) - 1 for x in n_ed])
