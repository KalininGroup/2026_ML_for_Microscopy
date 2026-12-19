"""Draws grating.png: the twin against measured lines of the calibration grating, and what the tests of the causes say.   python figure.py"""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from grating import DEPTH, G, PITCH, PX, RATIO, SET, X0, score

HERE = pathlib.Path(__file__).parent; M, T, N = "#d55e00", "#0072b2", "#8a94a0"; plt.rcParams.update({"font.size": 12.5, "axes.spines.top": False, "axes.spines.right": False})
P = json.loads((HERE / "grating_params.json").read_text()); R = json.loads((HERE / "grating.json").read_text()); L = json.loads((HERE / "loop_gain.json").read_text()); Y = np.load(HERE / "grating_lines.npz"); med = lambda r, k: float(np.median([q[k] for q in r]))
f, a = plt.subplots(2, 3, figsize=(20, 10)); e = np.array([q["error"] / s[1] for q, s in zip(R["methods"]["twin"], R["settings"])]); n = int(np.argsort(e)[len(e) // 2]); i = R["test"][n]                                                     # the held-out setting with the median error
_, y = score(i, (Y["height"][n], Y["amplitude"][n], Y["phase"][n]), P["lag_h"], P["lag_a"]); x = np.arange(256) * PX / 1000; m = G["height"][i]; b = np.polyval(np.polyfit(np.r_[x, x], (m - np.where(y[0] - np.polyval(np.polyfit(x, y[0].mean(0), 1), x) > 0, 1, 0) * DEPTH).ravel(), 1), x); lo = (X0[i] / PX + PITCH / PX - 8) * PX / 1000
for k, (u, v, t, l) in enumerate(((m - b, y[0] - b, "Height", "nm"), (G["amplitude"][i], y[1], "Error signal (amplitude)", "nm as recorded"), (G["phase"][i], y[2], "Phase", "degrees"))):
    a[0, k].plot(x, u[0], "o", ms=5, color=M, label="measured"); a[0, k].plot(x, v[0], "-", lw=1.8, color=T, label="twin"); a[0, k].set(xlim=(lo, lo + 3.2), title=t, xlabel="position (um)", ylabel=l)
a[0, 1].axhline(SET * G["setpoint"][i], color=N, lw=1, ls="--", label="perfect loop"); a[0, 1].legend(frameon=False); a[0, 0].legend(frameon=False, loc="center right")
g, r = np.array(L["grating_gain"]), np.array(L["grating_slope"]); ok = r[:, 1] > .8; q = a[1, 0]; q.plot(g[ok], r[ok, 0], "o", ms=5, color=T, label="grating, 60 settings"); q.plot(g[~ok], r[~ok, 0], "o", ms=5, mfc="none", color=T, label="same, no clear slope"); q.plot([10, 30, 50], [L["alscn"][f"4 lines/s, gain {k}"][0] for k in (10, 30, 50)], "s", ms=9, color=M, label="AlScN film, 4 lines/s"); z = np.array([0, 125]); q.plot(z, z * L["grating_per_unit"], "k", lw=.8)
q.set(title="Loop gain read from the lines", xlabel="gain typed into the instrument", ylabel="piezo speed per error (nm/s per nm)", xlim=(0, 205), ylim=(0, 26000)); q.legend(frameon=False, fontsize=11)
K = [("twin", "twin", T), ("loop with a hard wall, no force law", "loop, no force law", "#e69f00"), ("mean of the nearest lines", f"mean of the {R['lines averaged']} nearest lines", "#cc79a7"), ("nearest measured line", "nearest measured line", "#009e73"), ("flat guess", "perfect loop", N)]; o = np.argsort([s[1] for s in R["settings"]]); q = a[1, 1]
for k, l, c in K: q.semilogy([R["methods"][k][j]["error"] for j in o], "o", ms=6, color=c, label=f"{l}, median {med(R['methods'][k], 'error'):.2f}")
q.axhline(med(R["methods"]["same setting, line before"], "error"), color="k", lw=.8); q.text(19.4, .125, "line: microscope against itself", fontsize=10.5, ha="right")
q.set(title="Error signal, 20 held-out settings", xlabel="setting (small to large setpoint)", ylabel="rms error (nm)", ylim=(.1, 40)); q.legend(frameon=False, fontsize=10.5, loc="upper left")
c = {"twin": R["methods"]["twin"], **R["causes"]}; q = a[1, 2]; names = ["the twin", "one gain for all", "1.95 ms per pixel", "piezo 2 kHz", "amplitude scale 1", "no loss at touch", "no loss, free phase 90", "tip as in the curves", "shape: 100 nm tip", "shape: 35 deg cone"]; t = np.arange(len(c))[::-1]
q.barh(t + .2, [med(v, "error") / med(c["twin"], "error") for v in c.values()], .38, color=T, label="error signal"); q.barh(t - .2, [med(v, "phase") / med(c["twin"], "phase") for v in c.values()], .38, color=M, label="phase"); q.set_yticks(t, names); q.axvline(1, color="k", lw=.8); q.set(title="One change at a time", xlabel="median error / error of the twin"); q.legend(frameon=False, fontsize=11)
plt.tight_layout(); f.subplots_adjust(wspace=.52); plt.savefig(HERE / "grating.png", dpi=75); print("figure: setting", i, R["settings"][n])
