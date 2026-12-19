# figures for the dry run: before/after Ronchigram on one seed, and scores over all seeds
#   $env:PYTHONUTF8 = "1"; uv run python dryrun/figs.py
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import temview as tv
sys.path.insert(0, "dryrun")
import ronch_baseline as B

A = "video/assets/"
plt.rcParams.update({"font.size": 15, "font.family": "Calibri"})
SEED = 2
ext = [-45, 45, -45, 45]   # mrad

with tv.connect() as tem:
    tem.challenge("corrector-ronch", seed=SEED)
    before = tem.acquire().image
    s0 = tem.score()
    B.run(tem)
    after = tem.acquire().image
    s1 = tem.score()
    tem.end_challenge()

fig, ax = plt.subplots(1, 2, figsize=(8, 4.4))
for a, im, s, t in [(ax[0], before, s0, "start"), (ax[1], after, s1, "after the search")]:
    a.imshow(im, cmap="gray", extent=ext)
    a.add_patch(plt.Circle((0, 0), 30, fill=False, color="#d9822b", ls="--"))
    a.set_title(f"{t}\nscore {s['score']}, flat {s['flat_mrad']:.0f} mrad")
    a.set_xlabel("mrad")
ax[0].set_ylabel("mrad")
fig.tight_layout()
fig.savefig(A + "fig_ronch.png", dpi=150)
plt.close(fig)

rows = json.load(open("dryrun/baseline_scores.json"))
seeds = [r["seed"] for r in rows]
fig, ax = plt.subplots(figsize=(6, 5))
ax.bar(seeds, [r["score"] for r in rows], color="#1f6f8b")
ax.axhline(75, color="#d9822b", ls="--")
ax.text(7.55, 78, "aligned\n(75)", color="#d9822b", ha="center")
ax.set_xlabel("seed")
ax.set_ylabel("score")
ax.set_ylim(0, 105)
ax.set_xticks(seeds)
fig.tight_layout()
fig.savefig(A + "fig_ronch_scores.png", dpi=150)
plt.close(fig)
print("start", s0["score"], s0["phase_error"], "after", s1["score"], s1["phase_error"])
