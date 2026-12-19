"""Figure: frames of four series of the challenge, and results from the saved printout of test_made.py (240 new series).
python figure.py ../../outputs/1.10/test_kit22.txt -> figure.png"""
import csv, re, sys, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

R = []
for l in open(sys.argv[1]):
    m = re.match(r"(ok |BAD) (m\d+) (\w+) (\d+) (\w+) (.*?) *rate ([\d.]+) -> (\w+) (.*?) \| far ([\d.]+|nan) coarse ([\d.]+|nan) ", l)
    if m: R.append(dict(ok=m[1] == "ok ", id=m[2], sp=m[3], true=m[5], kind=m[6].split(" ")[0], why=m[9], coarse=float(m[11])))
print(len(R), "series read,", sum(not r["ok"] for r in R), "wrong")
NAME = dict(bio="protein", gr="graphene", sto="SrTiO3", si="silicon", au="gold", mof="MOF"); ORI = [("sample", "sample"), ("instru", "instrument"), ("beam", "beam")]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8"}); fig = plt.figure(figsize=(12, 12.2), dpi=120)
a, b = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.35, 1], left=.1, right=.985, bottom=.05, top=.365, wspace=.2))
ROWS = [("003", "SAMPLE", "graphene, labelled series 003", "Nothing happened: the same\npattern, moved a little, as\nthe stage log says."),
        ("011", "INSTRUMENT", "graphene, labelled series 011", "After frame 3 the atoms turn from\nbright to dark, all at once: a step of\nthe optics. The object is the same."),
        ("025", "BEAM", "graphene, labelled series 025", "The lattice itself is lost, a bit more\nat every frame: atoms are\nknocked out."),
        ("029", "SAMPLE", "SrTiO3, series 029, no label", "Our doubtful case. After frame 3 the\nlattice gets stronger. We think the holder\nhas settled and its smear ends, which the\nkit does not count as a fault. A micro-\nscopist: perhaps the instrument (focus).")]
D = pathlib.Path("../../ext/TEM-view-hackathon-2026/challenges/05-sample-instrument-beam/data"); C = {c["case"][5:]: c for c in csv.DictReader(open(D / "cases.csv"))}
ax = fig.subplots(4, 5, gridspec_kw=dict(left=.045, right=.70, bottom=.425, top=.965, wspace=.04, hspace=.06))
for k, (c, ans, name, words) in enumerate(ROWS):
    f = np.load(D / C[c]["file"])["frames"].astype(float); g = [gaussian_filter(q / q.mean(), .6) for q in f]; lo, hi = np.percentile(g, [.5, 99.5]); nm = 112 * float(C[c]["pixel_A"]) / 10
    for i in range(5):
        ax[k, i].imshow(g[i], cmap="gray", vmin=lo, vmax=hi); ax[k, i].set_xticks([]); ax[k, i].set_yticks([])
        if k == 0: ax[k, i].set_title(f"frame {i + 1}", fontsize=10)
    ax[k, 0].set_ylabel(f"{nm:.0f} nm wide"); q = ax[k, 4].get_position(); fig.text(.712, q.y1 - .012, ans, fontsize=12, fontweight="bold", va="top"); fig.text(.712, q.y1 - .033, name, fontsize=10, va="top", color="#555555"); fig.text(.712, q.y1 - .055, words, fontsize=10.5, va="top", linespacing=1.35)
fig.text(.045, .985, "A  What the program gets: five frames of one place, 2 seconds apart", fontsize=10.5); fig.text(.712, .972, "our answer", fontsize=10, color="#555555")
rng = np.random.default_rng(0); P = [r for r in R if r["sp"] in ("bio",)]
G = [("sample", "undamaged", "#257de0"), ("beam", "beam damage", "#f47230")]
for k, (o, n, c) in enumerate(G):
    q = [r for r in P if r["true"] == o]; y = k + rng.uniform(-.2, .2, len(q)); x = [100 * r["coarse"] for r in q]; w = np.array([r["ok"] for r in q])
    a.scatter(np.array(x)[w], y[w], s=42, color=c, ec="white", lw=.8); a.scatter(np.array(x)[~w], y[~w], s=46, marker="X", color=c, ec="#191919", lw=.8)
a.axvline(1.85, color="#191919", lw=1.2, ls="--"); a.text(1.95, 1.47, "our limit, 1.85 %", fontsize=9)
a.set_xscale("log"); a.set_xticks([.3, .5, 1, 2, 5, 10], ["0.3", "0.5", "1", "2", "5", "10"]); a.minorticks_off(); a.set_yticks([0, 1], [n for _, n, _ in G]); a.set_ylim(-.5, 1.6); a.set_xlabel("loss of agreement in the coarse detail, first to last frames, %"); a.set_title("B  Protein: damage fades the coarse detail (crosses = wrong answer)", loc="left", fontsize=10.5)
S = ["bio", "gr", "sto", "si", "au", "mof"]; M = np.full((6, 3), np.nan)
for i, s in enumerate(S):
    for j, (o, _) in enumerate(ORI):
        q = [r for r in R if r["sp"] == s and r["true"] == o]
        if q: M[i, j] = np.mean([r["ok"] for r in q]); b.text(j, i, f"{sum(r['ok'] for r in q)} of {len(q)}", ha="center", va="center", color="white")
        else: b.text(j, i, "not a case", ha="center", va="center", color="#9c9c9c", fontsize=8.5)
from matplotlib.colors import LinearSegmentedColormap
b.imshow(M, cmap=LinearSegmentedColormap.from_list("b", ["#cce3fd", "#257de0", "#0e3d7e"]), vmin=0, vmax=1.0, aspect="auto"); b.set_xticks(range(3), [n for _, n in ORI]); b.set_yticks(range(6), [NAME[s] for s in S]); b.set_xlabel("true origin"); b.set_title("C  Right answers on 240 new series", loc="left", fontsize=10.5); b.tick_params(length=0)
for s in ("top", "right"): a.spines[s].set_visible(False)
fig.savefig(pathlib.Path(__file__).parent / "figure.png")
