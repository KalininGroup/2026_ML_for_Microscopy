# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy", "matplotlib"]
# ///
"""Checks, tables and all figures (SIMULATION ONLY). Called by reproduce.py, which is the one entry command: uv run reproduce.py
    (run_all.py --fast is what it calls; without --fast the step also makes scan_bending.mp4)
The final estimator test is NOT repeated here: its stored summary (results/final_summary.json) is plotted."""
import json, os, sys
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)

from twin import *
import final

os.makedirs("figs", exist_ok=True); os.makedirs("results", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 160})
BLUE, ORANGE, GREEN, PINK, SKY, GREY, RED = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#777777", "#D55E00"
XYZ = [BLUE, ORANGE, GREEN]
J = json.load(open("programmes.json"))
P = TwinParams()
EXT = [0, FOV, FOV, 0]

def prog(d, **kw): d = {**d, **kw}; return Programme.ramp_hold_cool(d["mode"], d["value"], d["t_heat"], d["t_hold"], d["t_cool"], d["t_after"])
def show(ax, z, t, lim=None, unit=True):
    im = ax.imshow(z, extent=EXT, cmap="viridis", **(dict(vmin=lim[0], vmax=lim[1]) if lim else {}))
    th = np.linspace(0, 6.3, 40)
    for cx in (220, 500, 780):
        for cy in (220, 500, 780): ax.plot(cx + 55 * np.cos(th), cy + 55 * np.sin(th), color="w", lw=.7, ls=":")
    ax.set_title(t, fontsize=9); ax.set_xticks([0, 500, 1000]); ax.set_yticks([0, 500, 1000]); ax.set_xlim(0, FOV); ax.set_ylim(FOV, 0)
    for s in ax.spines.values(): s.set_visible(False)
    return im
def rms(z): return np.sqrt(np.mean(z ** 2))

def load_final_levels():
    if os.path.exists("results/final_summary.json"):
        return json.load(open("results/final_summary.json"))["levels_D3_nm"]
    return None

# ------------------------------------------------------------ checks
C = checks()
with open("results/checks.txt", "w") as f:
    for c in C:
        line = "%-58s %10.3g  limit %-8g %s" % (c[0], c[1], c[2], "PASS" if c[3] else "FAIL"); print(line); f.write(line + "\n")
assert all(c[3] for c in C)

sims = {k: (prog(J[k]), simulate(P, prog(J[k]), seed=1)) for k in ("run_1", "run_2", "power_hold")}
REF = surface(*raster()[1:])

# ------------------------------------------------------------ fig 1: temperatures, sensors, drift
fig, ax = plt.subplots(3, 3, figsize=(12, 8.2), sharex="col", gridspec_kw=dict(hspace=.28, wspace=.24))
names = {"run_1": "Run 1: 5 K/min, hold 40 min", "run_2": "Run 2: 1 K/min, hold 15 min", "power_hold": "Constant POWER hold (2 W)"}
for j, (k, (pr, s)) in enumerate(sims.items()):
    t = s["t"] / 60; h = [x / 60 for x in pr.phases["hold"]]
    for i, c in [(STAGE, RED), (HOLDER, ORANGE), (SAMPLE, GREEN), (HEAD, BLUE), (FRAME, GREY)]:
        ax[0, j].plot(t, s["T"][:, i], color=c, label=PARTS[i])
    for i, c in enumerate([RED, ORANGE, GREEN, GREY]): ax[1, j].plot(t, s["sensors"][:, i], color=c, lw=.8, label=f"S{i+1}")
    for i in range(3): ax[2, j].plot(t, s["drift"][:, i], color=XYZ[i], label=AXES[i])
    for a in ax[:, j]: a.axvspan(*h, color="#f1f1f1", zorder=0)
    ax[0, j].set_title(names[k]); ax[2, j].set_xlabel("time (min)")
    a, b = int(pr.phases["hold"][0]), int(pr.phases["hold"][1])
    d10 = s["drift"][min(a + 600, b)] - s["drift"][a]
    ax[2, j].set_title("first 10 min of hold: X %+.0f, Y %+.0f, Z %+.0f nm" % tuple(d10), fontsize=8.5, fontweight="normal")
ax[0, 0].set_ylabel("part temperature\n(K above room)"); ax[1, 0].set_ylabel("sensor reading\n(K above room)"); ax[2, 0].set_ylabel("sample vs tip (nm)")
ax[0, 0].legend(fontsize=8, loc="center", bbox_to_anchor=(.55, .33)); ax[1, 0].legend(fontsize=8); ax[2, 0].legend(fontsize=8, loc="upper right")
fig.suptitle("The stage is steady in the grey hold, the parts behind it are not, so the tip keeps moving (simulation)", x=.125, ha="left", fontweight="bold", y=.95)
fig.savefig("figs/fig1_temperatures_sensors_drift.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------ fig 2: reference and distorted images
pr, s = sims["run_1"]; h0 = pr.phases["hold"][0]
raw, d = scan(s, h0)
late, dl = scan(s, h0 + 1800)
Lv0 = level_lines
def pillar(z, cx, cy):
    _, x, y = raster(); m = np.hypot(x - cx, y - cy) < 135
    lv = np.where(m, Lv0(z), -99); k = np.unravel_index(lv.argmax(), lv.shape); return x[k] - cx, y[k] - cy, z[k]
pillars_out = []
with open("results/pillars_run1.csv", "w") as f:
    f.write("pillar,shift_x_nm,shift_y_nm,raw_top_nm,reference_top_nm\n")
    for cy in (220, 500, 780):
        q0, q1 = pillar(raw, 500, cy), pillar(REF, 500, cy)
        f.write("x500_y%d,%.0f,%.0f,%.1f,%.1f\n" % (cy, *q0, q1[2]))
        pillars_out.append({"pillar": f"x500_y{cy}", "shift_x_nm": round(float(q0[0])), "shift_y_nm": round(float(q0[1])),
                            "raw_top_nm": round(float(q0[2]), 1), "reference_top_nm": round(float(q1[2]), 1)})
json.dump(pillars_out, open("results/pillars_run1.json", "w"), indent=2)
print(open("results/pillars_run1.csv").read())
fig, ax = plt.subplots(1, 4, figsize=(15, 4.1), layout="constrained")
L0 = (-3, 24); Lv = lambda z: level_lines(z)
for a, (z, t, lim) in zip(ax, [(REF, "Reference surface", L0), (raw, "Scan from the start of the hold\nraw: vertical drift dominates", None),
                               (Lv(raw), "same scan, lines levelled\nsideways drift shifts and bends", L0), (Lv(late), "Scan 30 min into the hold\nlines levelled", L0)]):
    fig.colorbar(show(a, z, t, lim), ax=a, shrink=.75, pad=.03, label="height (nm)"); a.set_xlabel("x (nm)")
ax[0].set_ylabel("y (nm), scanned top to bottom")
fig.suptitle("Same surface, same scan (512 s, simulation). Dotted circles: true pillar positions. Drift X/Y/Z %.0f/%.0f/%.0f nm, 30 min later %.0f/%.0f/%.0f nm" %
             (*np.ptp(d.reshape(-1, 3), 0), *np.ptp(dl.reshape(-1, 3), 0)), x=.01, ha="left", fontsize=10.5, fontweight="bold")
fig.savefig("figs/fig2_reference_and_distorted.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------ fig 3: heating rate and hold time
rows = []
def measure(tag, pr, t0):
    s = simulate(P, pr, seed=2); z, d = scan(s, t0); q = np.ptp(d.reshape(-1, 3), 0)
    rows.append((tag, *q, rms(Lv(z) - Lv(REF)), rms(z - REF))); return z
fig, ax = plt.subplots(3, 4, figsize=(13, 10), gridspec_kw=dict(hspace=.38, wspace=.25))
b = J["run_1"]
for a, th in zip(ax[0], J["sweep_heating_s"]):
    pr = prog(b, t_heat=th); z = measure(f"heating {th} s ({15*60/th:.0f} K/min), scan at plateau start", pr, pr.phases["hold"][0])
    show(a, Lv(z), f"heated at {15*60/th:.0f} K/min", L0)
for a, w in zip(ax[1], J["sweep_wait_s"]):
    pr = prog(b, t_heat=45, t_hold=3000); z = measure(f"20 K/min, scan {w/60:.0f} min after plateau start", pr, pr.phases["hold"][0] + w)
    show(a, Lv(z), f"waited {w/60:.0f} min in the hold", L0)
for a, hld in zip(ax[2], J["sweep_hold_s"]):
    pr = prog(b, t_hold=hld, t_after=3000); t0 = pr.phases["cooling"][0] + J["run_1"]["t_cool"] + 600
    z = measure(f"hold {hld/60:.0f} min, scan 10 min after cooling ended", pr, t0); show(a, Lv(z), f"held {hld/60:.0f} min", L0)
for a, r in zip(ax.ravel(), rows): a.set_xlabel("drift in scan X %.0f  Y %.0f  Z %.0f nm" % r[1:4], fontsize=8.5)
for a, t in zip(ax[:, 0], ["heating rate\n(scan starts with the plateau)", "waiting time\n(heated at 20 K/min)", "hold duration\n(scan 10 min after cooling)"]): a.set_ylabel(t, fontweight="bold")
fig.suptitle("Only the temperature programme changes between panels (instrument and surface fixed, lines levelled, simulation)", x=.125, ha="left", fontweight="bold", y=.93)
fig.savefig("figs/fig3_programme_effect.png", bbox_inches="tight"); plt.close(fig)
prog_out = []
with open("results/programme_effect.csv", "w") as f:
    f.write("case,X_range_nm,Y_range_nm,Z_range_nm,levelled_image_error_nm,raw_image_error_nm\n")
    for r in rows:
        f.write('"%s",%.1f,%.1f,%.1f,%.2f,%.1f\n' % r); print(r[0], np.round(r[1:], 1))
        prog_out.append({"case": r[0], "X_range_nm": round(float(r[1]), 1), "Y_range_nm": round(float(r[2]), 1),
                         "Z_range_nm": round(float(r[3]), 1), "levelled_image_error_nm": round(float(r[4]), 2),
                         "raw_image_error_nm": round(float(r[5]), 1)})
json.dump(prog_out, open("results/programme_effect.json", "w"), indent=2)

# ------------------------------------------------------------ fig 4: final estimator test (stored, run once)
L = load_final_levels()
if L is not None:
    arms = [("none", "no correction", GREY), ("rate before", "constant rate, measured before the scan", GREY), ("instant V3", "instant sensor map", SKY),
            ("old two-lag P1", "old two-lag (one power run)", ORANGE), ("bank V3", "this work: sensors only (slow-lag bank)", BLUE),
            ("revisits live", "re-visits only, live", PINK), ("fused bank V3 live", "this work: sensors + re-visits, live", BLUE),
            ("revisits after", "re-visits only, after the scan", PINK), ("fused bank V3 after", "this work: sensors + re-visits, after the scan", BLUE)]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True, gridspec_kw=dict(wspace=.08))
    for a, (m, p, t) in zip(ax, [("temperature", "hold early", "Temperature hold, from plateau start"), ("temperature", "hold late", "Temperature hold, 15 min later"), ("power", "hold early", "Constant power, from its start")]):
        block = L[f"{m}|{p}"]
        for i, (k, l, c) in enumerate(arms):
            v = block[k]; a.plot([v["lo"], v["hi"]], [i, i], color=c, lw=3, solid_capstyle="round"); a.plot(v["mean"], i, "o", color=c, ms=7)
            a.text(v["hi"] * 1.25, i, "%.1f" % v["mean"] if v["mean"] < 100 else "%.0f" % v["mean"], va="center", fontsize=8.5)
        a.set_xscale("log"); a.set_xlim(.5, 3000); a.set_title(t); a.set_xlabel("3D drift error during the scan (nm, log scale)"); a.grid(axis="x", color="#e6e6e6", lw=.6); a.set_axisbelow(True)
    ax[0].set_yticks(range(len(arms)), [x[1] for x in arms]); ax[0].invert_yaxis()
    fig.suptitle("40 random simulated instruments, 4 new programmes each: mean error and 95% interval (simulation)", x=.125, ha="left", fontweight="bold", y=1.0)
    fig.savefig("figs/fig4_estimators.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------ fig 5: correcting one recorded image (illustration)
from estimators import CFG, Linear, f_bank, fuse
from worlds import make_world, calibration, remount, tests, interp
rng = np.random.default_rng([3000, 1]); p, _ = make_world(rng); cal = calibration(p, rng); q = remount(p, rng)
T = tests(q, rng)[0]; m = Linear(f_bank, cal["V3"], CFG); t0 = T["prog"].starts["hold early"]
tt = t0 + raster()[0]; img, dtrue = scan(dict(t=T["t"], drift=T["truth"]), t0)
pred = m.predict(T["sensors"]); e1 = (interp(T["t"], pred, tt.ravel()) - interp(T["t"], pred, np.array([t0]))).reshape(tt.shape + (3,))
tr, zr = T["revisits"]["hold early"]; e2 = fuse(m, T["sensors"], tr[1:], zr[1:], tt.ravel(), False).reshape(e1.shape)
fig, ax = plt.subplots(1, 4, figsize=(15, 4.1), layout="constrained")
for a, (z, t) in zip(ax, [(REF, "Reference"), (Lv(img), "Recorded (lines levelled)"), (unwarp(img, e1), "Corrected: four sensors only"), (unwarp(img, e2), "Corrected: sensors + re-visits")]):
    z2 = z - np.nanmedian(z - REF) if t.startswith("Corr") else z
    er = np.sqrt(np.nanmean((z2 - (Lv(REF) if "level" in t else REF)) ** 2))
    fig.colorbar(show(a, z2, t + ("" if t == "Reference" else "\nheight error %.1f nm" % er), L0), ax=a, shrink=.75, pad=.03, label="height (nm)")
fig.suptitle("Correcting a recorded image from a simulated instrument (illustration, one case). White: area never scanned.", x=.01, ha="left", fontweight="bold")
fig.savefig("figs/fig5_corrected_image.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------ animation
if "--fast" not in sys.argv:
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    pr, s = sims["run_1"]; z, d = scan(s, h0); z = Lv(z); tl = raster()[0][:, 0]
    fig, ax = plt.subplots(1, 3, figsize=(12.8, 4.4), gridspec_kw=dict(width_ratios=[1, 1, 1.25], wspace=.25, left=.05, right=.98, top=.84, bottom=.13))
    show(ax[0], REF, "True surface", L0); buf = np.full_like(z, np.nan); im = show(ax[1], buf, "What the AFM records", L0); im.set_clim(*L0)
    l0 = ax[0].axhline(0, color="w", lw=1); tip, = ax[0].plot([], [], color=RED, lw=1.5)
    for i in range(3): ax[2].plot(tl / 60, d[:, 0, i], color=XYZ[i], alpha=.25)
    li = [ax[2].plot([], [], color=XYZ[i], lw=2, label=f"{AXES[i]} drift (nm)")[0] for i in range(3)]
    a2 = ax[2]; k = slice(int(h0), int(h0) + 513); a2.set_xlabel("minutes since the stage reached its set temperature"); a2.legend(loc="center right")
    ti = a2.set_title("")
    fig.suptitle("The stage temperature is constant. The image still bends. (simulation)", fontweight="bold", x=.05, ha="left")
    st = s["T"][k, STAGE]
    def fr(i):
        i = min(i, 127); buf[:i + 1] = z[:i + 1]; im.set_data(buf); l0.set_ydata([i * FOV / 128] * 2)
        x = np.arange(128) * FOV / 128; tip.set_data(x - d[i, :, 0], i * FOV / 128 - d[i, :, 1])
        for j in range(3): li[j].set_data(tl[:i + 1] / 60, d[:i + 1, 0, j])
        ti.set_text("stage %.1f K above room" % st[int(tl[i])]); return []
    FuncAnimation(fig, fr, frames=128 + 24, blit=False).save("figs/scan_bending.mp4", writer=FFMpegWriter(fps=16, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-threads", "2"]), dpi=120)
    plt.close(fig)
print("done: figs/, results/")
