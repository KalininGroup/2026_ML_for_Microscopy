"""Figure of the README from the results of check.py: an answered and a refused recorded pattern, the rough move, known tilts found back, alpha and beta corrections. python figure.py -> result.png"""
import json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from bands import solve, name, prepare, total, SCALE
from data import frames
from far import EYE
from tilt import A, B, R0, pole, s, tilt, direction, correction
SOFT, BLUE, ORANGE = "#666666", "#257de0", "#f47230"; plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.titlesize": 12})
LABEL = {"004": "004", "2-20": r"$2\bar{2}0$", "(1-11)": r"$1\bar{1}1$", "~(1-11)": r"$\bar{1}11$", "(1-13)": r"$1\bar{1}3$", "~(1-13)": r"$\bar{1}13$"}
fig, ax = plt.subplots(2, 3, figsize=(15.5, 10.4), layout="constrained"); ax = ax[[0, 1, 1, 1, 0, 0], [0, 0, 1, 2, 1, 2]]

f = next(f for f in frames("../../data/1.28") if f["tilt"] == (-2.33, .24)); q = solve(f["img"]); m = name(q); d = prepare(f["img"])[0]; b, p = q["beam"], q["pole"]; h = 150; e = np.array([-h, h, h, -h]) / SCALE; x0, y0 = int(round(b[0])), int(round(b[1]))
a = ax[0]; a.imshow(gaussian_filter(d, 1)[y0 - h:y0 + h, x0 - h:x0 + h], cmap="gray", vmin=-.35, vmax=.35, extent=e); o = (p - b) / SCALE
for v, n, use in zip(q["bands"], m["names"], q["used"]):
    if not use: continue
    u = np.array([np.cos(v["angle"]), np.sin(v["angle"])])
    for g in (-1, 1): l = o + g * u * np.array([1.6, 5.1])[:, None]; a.plot(*l.T, color=ORANGE, lw=1.3)
    t = o + u * 5.6 * (1 if abs(o[1] + u[1] * 5.6) < 6.4 else -1); a.text(*t, LABEL.get(n, n), color="white", ha="center", va="center", fontsize=10, bbox=dict(fc="black", ec="none", alpha=.6, pad=1.5))
a.plot(*o, "o", mfc="none", mec=ORANGE, ms=13, mew=2.5); a.plot(0, 0, "+", color=BLUE, ms=13, mew=3); a.set_xlim(-6.9, 6.9); a.set_ylim(6.9, -6.9); a.set_xlabel("degrees"); a.set_title("Answered (α = -2.33°, β = 0.24°):\nbands found and named, pole (circle), beam (+)")

f = next(f for f in frames("../../data/1.28") if f["name"].startswith("21.18.00")); r = next(r for r in R0 if r["frame"] == "21.18.00"); d, _, b = prepare(f["img"]); x0, y0 = int(round(b[0])), int(round(b[1])); o = np.array(r["pole"])
a = ax[4]; a.imshow(gaussian_filter(d, 1)[y0 - h:y0 + h, x0 - h:x0 + h], cmap="gray", vmin=-.35, vmax=.35, extent=e); a.annotate("", o, (0, 0), arrowprops=dict(arrowstyle="-", color=ORANGE, lw=2.5, ls="--", shrinkA=8, shrinkB=8)); a.plot(*o, "o", mfc="none", mec=ORANGE, ms=13, mew=2.5); a.plot(0, 0, "+", color=BLUE, ms=13, mew=3)
t = np.array(EYE["21.18.00"]); a.plot(*t, "s", mfc="none", mec="#00b050", ms=15, mew=2.5); a.text(t[0] - .2, t[1] + 2.6, "bands meet here\n(by eye)", color="white", ha="center", va="center", fontsize=11, bbox=dict(fc="black", ec="none", alpha=.6, pad=1.5)); a.text(5., .9, "our reading:\ntoo far", color="white", ha="center", va="center", fontsize=11, bbox=dict(fc="black", ec="none", alpha=.6, pad=1.5)); a.set_xlim(-6.9, 6.9); a.set_ylim(6.9, -6.9); a.set_xlabel("degrees"); a.set_title("Refused (α = -0.80°, β = -0.89°): only the\ndirection is given, the distance is wrong")

F = [r for s_ in (4, 5) for r in json.load(open("results/simulated_%d.json" % s_))]; N = [r for r in F if not r["accepted"] and len(r["bands"]) >= 4]; a = ax[5]
x = [np.hypot(*r["tilt"]) for r in N]; y = [np.hypot(*np.subtract(r["pole"], r["tilt"])) for r in N]; a.plot([3, 6], [3, 6], color="#c2c2c2", lw=2, label="without moving"); a.axhline(2, color=SOFT, ls="--", lw=1, label="limit of our rule: 2°"); a.plot(x, y, "o", color=ORANGE, ms=8, mec="white", label="after one rough move"); a.set_ylim(0, 8.5)
a.set_xlabel("true tilt before the move (°)"); a.set_ylabel("true tilt left after the move (°)"); a.set_title("New simulated patterns that are refused:\nwhat one rough move leaves"); a.spines[["top", "right"]].set_visible(False); a.grid(color="#e7e7e7"); a.set_axisbelow(True); a.legend(frameon=False, fontsize=11, loc="upper left")

T, P, ok = [np.array([r[k] for r in json.load(open("results/simulated.json"))]) for k in ("tilt", "pole", "accepted")]; a = ax[1]; a.plot(*T.T, "o", mfc="none", mec=SOFT, ms=11, mew=1.2, label="true tilt"); a.plot(*P[ok].T, "o", color=BLUE, ms=5, label="found"); a.plot(*T[~ok].T, "x", color=ORANGE, ms=7, mew=2, label="no answer given (true tilt)"); a.add_patch(plt.Circle((0, 0), 4, fill=False, ls="--", ec=SOFT, lw=1))
a.set_aspect("equal"); a.set_xlim(-6.3, 6.3); a.set_ylim(-5.6, 7); a.legend(frameon=False, fontsize=10, loc="upper center", ncol=3, columnspacing=.8, handletextpad=.2); a.set_xlabel("tilt, first axis (°)"); a.set_ylabel("tilt, second axis (°)"); a.set_title(f"{len(T)} simulated patterns with known tilt\n(dashed: 4°)")

u, _ = direction(A)
for a, k, run, t in ((ax[2], A, 0, "α series: correction read from one pattern\nagainst the recorded α"), (ax[3], B, 1, "β series: the correction does not follow\nthe recorded β")):
    k = k[np.argsort(tilt[k, run])]; C = np.array([correction(i, u) for i in k]); z = (tilt[A, 0] + [correction(i, u)[0] for i in A]).mean() if run == 0 else np.mean([.24 + correction(i, u)[1] for i in A]); x = np.array([tilt[k, run].min() - .2, tilt[k, run].max() + .2])
    a.plot(x, z - x, color="#c2c2c2", lw=2, label="expected: 1° per stage degree"); a.errorbar(tilt[k, run], C[:, run], 2 * s[k], fmt="o", color=BLUE, ms=7, mec="white", capsize=3, label="from the pattern, ± 2 stated uncertainties")
    a.set_xlabel(f"recorded {'αβ'[run]} (°)"); a.set_ylabel(f"tilt to make along {'αβ'[run]} (°)"); a.set_title(t); a.spines[["top", "right"]].set_visible(False); a.grid(color="#e7e7e7"); a.set_axisbelow(True); a.legend(frameon=False, fontsize=10, loc="upper left"); a.set_ylim(*((-4, 5.2) if run == 0 else (-1.2, 3.6)))
fig.savefig("result.png", dpi=85)
