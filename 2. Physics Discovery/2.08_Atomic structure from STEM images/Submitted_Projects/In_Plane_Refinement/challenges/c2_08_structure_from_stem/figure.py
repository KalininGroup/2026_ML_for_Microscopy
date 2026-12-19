"""Figure of the README, from saved answers (nothing is solved again): one test image, our crystal and the true one, and the errors on all test crystals.
python figure.py -> example.png, and outputs/2.08/errors_test.json. Needs outputs/2.08/final_test.json (final.py) and the dataset."""
import itertools, json, pathlib
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from data import load, ROOT
from solve import PX, N, References, baseline, lat2, score
HERE = pathlib.Path(__file__).resolve().parent; COL = ("#257de0", "#f47230", "#00b894")
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "axes.titlesize": 11.5})
T = {d["id"]: d for d in load("test")}; R = json.load(open(ROOT / "outputs/2.08/final_test.json")); refs = References(load("train")); ours, base, ids = [], [], []
for i, p, *_ in R: ids.append(i); b = baseline(T[i], refs); base.append(score(b, T[i])); ours.append(score(p, T[i]) if p else base[-1])
rm = lambda S: np.array([s["rmsA"] if s and s["rmsA"] is not None else np.nan for s in S], float); da = lambda S: np.array([s["a"] for s in S], float); o, b = rm(ours), rm(base)
for n, S, r in (("ours", ours, o), ("closest known crystal, no image", base, b)): print(f"{n}: matched {np.isfinite(r).sum()} of {len(r)}, RMSD mean {np.nanmean(r):.3f} median {np.nanmedian(r):.3f} A, below 0.1 A {(r < .1).sum()}, error on a mean {da(S).mean():.3f} median {np.median(da(S)):.3f}")
json.dump([dict(id=i, formula=T[i]["formula"], atoms=len(T[i]["el"]), ours=None if np.isnan(x) else x, baseline=None if np.isnan(y) else y) for i, x, y in zip(ids, o, b)], open(ROOT / "outputs/2.08/errors_test.json", "w"))
w = np.argsort(-np.where(np.isnan(o), 9, o))[:12]; print("worst:", [(T[ids[k]]["formula"], len(T[ids[k]]["el"]), round(float(o[k]), 2)) for k in w]); n = np.array([len(T[i]["el"]) for i in ids])
for q in sorted(set(n)): print(q, "atoms:", (n == q).sum(), "crystals, mean RMSD %.3f, no match %d" % (np.nanmean(o[n == q]), np.isnan(o[n == q]).sum()))

# example: GaS, a layered material that has been made (most C2DB crystals are computed only and never made), with an error close to the median
k = ids.index("Ga2S2-ac002f4ce724_1x1x1_001"); d, p = T[ids[k]], R[k][1]; print("example", ids[k], d["formula"], "RMSD %.3f A" % o[k], "a true %.3f ours %.3f" % (d["abc"][0], p["abc"][0]))
fig, ax = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained", gridspec_kw=dict(width_ratios=(1, 1.35))); L = np.array(p["L"]); X = np.array(p["x"])[:, :2] @ L; el = sorted(set(p["el"]), key=p["el"].index)
ax[0].imshow(d["img"], cmap="gray", extent=(0, N * PX, N * PX, 0)); g = np.array(list(itertools.product(range(-12, 13), repeat=2))) @ L
for e, c in zip(el, COL):
    q = np.concatenate([x + g for x, u in zip(X, p["el"]) if u == e]); q = q[((q > 0) & (q < N * PX)).all(1)]; ax[0].plot(q[:, 1], q[:, 0], "o", mfc="none", mec=c, mew=1.6, ms=9, label=e)
ax[0].set_title(f"Test image of {d['formula']} and the atoms we find"); ax[0].set_xlabel("Å"); ax[0].set_ylabel("Å"); ax[0].legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, frameon=False, fontsize=10)
E_ = np.logspace(-2.7, .3, 28)
for v, c, l in ((b, "#f47230", f"closest known crystal, image not used ({np.isfinite(b).sum()} matched)"), (o, "#257de0", f"our method ({np.isfinite(o).sum()} matched)")):
    s = np.sort(v[np.isfinite(v)]); ax[1].step(np.r_[.002, s, 3], np.r_[0, np.arange(1, len(s) + 1), len(s)] / len(v) * 100, where="post", color=c, lw=2, label=l)
ax[1].axvline(.1, color="#666666", ls="--", lw=1.5); ax[1].text(.107, 4, "target 0.1 Å", color="#666666"); ax[1].set_xscale("log"); ax[1].set_xlim(.003, 2); ax[1].set_ylim(0, 124); ax[1].set_yticks(range(0, 101, 20)); ax[1].set_xticks([.01, .1, 1], ["0.01", "0.1", "1"]); ax[1].set_xlabel("error of the atom positions, RMSD (Å)"); ax[1].set_ylabel("share of the 352 test crystals below (%)"); ax[1].set_title("Test set: how many crystals are this good or better"); ax[1].legend(frameon=False, fontsize=10, loc="upper left"); ax[1].grid(color="#e7e7e7"); ax[1].set_axisbelow(True)
for x in ax[1:]: x.spines[["top", "right"]].set_visible(False)
fig.savefig(HERE / "example.png", dpi=110, bbox_inches="tight")
