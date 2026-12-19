"""What the twin is for: change one thing, see what the microscope would show. Draws twin.png.   python demo.py"""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from twin import Lever, Loop, Sample, Twin

HERE = pathlib.Path(__file__).parent; B, O, G, K = "#2a6fbb", "#d9730d", "#3a8f5c", "#333333"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

# ---- demonstration: a step 10 nm high, and a patch ten times softer and twice as sticky that is perfectly flat
n = 256; x = np.arange(n) * 1000 / n; h = np.where((x > 200) & (x < 450), 10., 0.); E = np.full(n, 3.); Hk = np.full(n, .1); p = (x > 600) & (x < 850); E[p] = .3; Hk[p] = .2; maps = dict(E=E, H=Hk)
t = Twin(Lever(21.3, 270e3, 450), Sample(3., 10., .1, 100., .3), Loop(gain=1500., noise=2e-4)); f, a = plt.subplots(2, 3, figsize=(17, 8.6)); show = {}
for rate, c in ((1., B), (8., O)):
    s = t.scan(h, 20., .7, rate, maps); a[0, 0].plot(x, s["height"][0] - np.median(s["height"][0][:30]), color=c, label=f"{rate:g} lines/s, trace"); a[0, 0].plot(x, s["height"][1] - np.median(s["height"][1][-30:]), color=c, ls=":", label=f"{rate:g} lines/s, retrace"); a[0, 1].plot(x, s["phase"][0], color=c, label=f"{rate:g} lines/s")
    show[f"rate {rate:g}"] = dict(phase_hard=float(np.median(s["phase"][0][~p])), phase_soft=float(np.median(s["phase"][0][p][20:])), false_height=float(np.median(s["height"][0][p][20:]) - np.median(s["height"][0][-20:])))
a[0, 0].plot(x, h, "k", lw=.8, label="true surface"); a[0, 0].legend(fontsize=9.5, frameon=False, ncol=2); a[0, 0].set(title="Tapping: speed blurs the step", xlabel="position (nm)", ylabel="height (nm)", ylim=(-8, 24)); a[0, 1].legend(frameon=False); a[0, 1].set(title="Tapping: the flat soft patch shows in the phase", xlabel="position (nm)", ylabel="phase (deg)"); a[0, 1].axvspan(600, 850, color="0.92", zorder=0); a[0, 0].axvspan(600, 850, color="0.92", zorder=0)
sp = np.linspace(.3, .95, 14)
for A0, c in ((10., G), (20., B), (40., O)):
    q = t.approach(A0, stop=0., speed=500.); i = [np.abs(q["amplitude"] / A0 - v).argmin() for v in sp]; a[0, 2].plot(sp, np.maximum(q["peak_force"][i], 0), "o-", color=c, label=f"free amplitude {A0:g} nm"); show[f"peak force, A0 {A0:g}, setpoint 0.7"] = float(np.interp(.7, sp, q["peak_force"][i]))
a[0, 2].legend(frameon=False); a[0, 2].set(title="Tapping: peak force (not shown by a real AFM)", xlabel="setpoint / free amplitude", ylabel="peak push (nN)")
c = Twin(Lever(.2, 15e3, 5.), Sample(.3, 10., .2, 0., .165), Loop(gain=3000., noise=2e-4)); ap, re = c.contact_curve(80., -30., 2e3, 1600)
for e, col in ((.3, B), (10., O)):
    ap, re = c.but(E=e).contact_curve(80., -30., 2e3, 1600); a[1, 0].plot(ap["z"], ap["force"], color=col, label=f"E = {e:g} GPa, approach"); a[1, 0].plot(re["z"], re["force"], color=col, ls=":", label="retract")
a[1, 0].legend(frameon=False, fontsize=10); a[1, 0].set(title="Contact: jump in, pull-off", xlabel="piezo height (nm)", ylabel="force (nN)")
for gain, col in ((3000., B), (300., O)):
    s = c.but(gain=gain, E=10.).contact_scan(h, 5., 2.); a[1, 1].plot(x, s["force"][0], color=col, label=f"gain {gain:g} /s"); show[f"contact, gain {gain:g}: largest force"] = float(s["force"][0].max())
a[1, 1].axhline(5, color="k", lw=.8); a[1, 1].legend(frameon=False); a[1, 1].set(title="Contact: a low gain presses on the step (set 5 nN)", xlabel="position (nm)", ylabel="force (nN)")
for load, col in ((2., B), (20., O)):
    s = c.contact_scan(np.zeros(n), load, 2., dict(E=np.where(p, .3, 10.), H=np.full(n, .2))); q = s["height"][0] - np.median(s["height"][0][:50]); a[1, 2].plot(x, q, color=col, label=f"load {load:g} nN"); show[f"contact, load {load:g}: false depth of the soft patch"] = float(np.median(q[p]))
a[1, 2].legend(frameon=False); a[1, 2].set(title="Contact: a flat soft patch looks like a hole", xlabel="position (nm)", ylabel="height (nm)"); plt.tight_layout(); plt.savefig(HERE / "twin.png", dpi=80); print(json.dumps(show, indent=1)); (HERE / "demo.json").write_text(json.dumps(show))
