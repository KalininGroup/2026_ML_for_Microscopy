import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
rf = Path(r"C:/Temp/mic-hackathon-3/team/rf/ResolveFusion"); out = Path(r"C:/Temp/mic-hackathon-3/team/repo/docs/confidence_figures")
q = np.load(rf / "maps/H2Pc_84.npz"); a = np.where(q["valid"], q["Hz"], np.nan); cy, cx = q["center_yx"]; d = float(q["pitch"]); h = int(11 / d)
a = a[max(0, int(cy) - h):int(cy) + h, max(0, int(cx) - h):int(cx) + h]
buck = np.load(rf / "library/H2Pc_ref.npy")[1, 2]; flat = np.load("H2Pc_mmff.npy")[1, 2]
B = json.load(open("RF0/rescore_baseline.json")); M = json.load(open("RF2/rescore_mmff.json"))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 2.2]), constrained_layout=True)
for x, im, t in zip(ax[:3], [a, buck, flat], ["Measured H2Pc (H2Pc_84)", "Simulated, library model\n(bent by 1.5 angstrom)", "Simulated, flat model"]):
    x.imshow(im, cmap="gray", origin="lower"); x.set_title(t, fontsize=10); x.set_xticks([]); x.set_yticks([])
    for s in x.spines.values(): s.set_visible(False)
unk = [k for k in M if k not in ("H2Pc", "PTCDA", "repeat")]
names = ["H2Pc, library model\n(wrong: rank 9)", "H2Pc repeats, library model\n(wrong: rank 2)", "PTCDA (right)", "H2Pc, flat model (right)", "H2Pc repeats, flat model (right)", "largest lead among\n13 unknown fields"]
vals = [B["H2Pc"]["lead"], B["repeat"]["lead"], M["PTCDA"]["lead"], M["H2Pc"]["lead"], M["repeat"]["lead"], max(M[k]["lead"] for k in unk)]
cols = ["#b3261e", "#b3261e", "#2563a8", "#2563a8", "#2563a8", "#8a94a0"]
ax[3].barh(names[::-1], vals[::-1], color=cols[::-1])
for i, v in enumerate(vals[::-1]): ax[3].text(v + .003, i, f"{v:.3f}", va="center", fontsize=9)
ax[3].set_xlim(0, .21); ax[3].set_xlabel("lead of the top candidate over the second (score units)"); ax[3].set_title("Lead on measured images", loc="left", fontsize=10); ax[3].tick_params(axis="y", labelsize=8.5)
fig.savefig(out / "h2pc_flat_test.png", dpi=150); print([round(v, 4) for v in vals], sorted(round(M[k]["lead"], 4) for k in unk))
