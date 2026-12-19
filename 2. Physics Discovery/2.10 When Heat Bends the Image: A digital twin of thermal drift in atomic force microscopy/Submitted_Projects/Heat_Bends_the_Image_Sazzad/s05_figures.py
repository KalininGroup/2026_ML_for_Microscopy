import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
SIM = "outputs/sim/"
OUT = "figures"
NODE_COLORS = ["#d94f2b", "#d9822b", "#e3b23c", "#2a78c8", "#7f5fbf", "#555555", "#3a9e5f"]
AX_COLORS = ["#2a78c8", "#d9822b", "#3a9e5f"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs(OUT, exist_ok=True)

# --- figure 1: thermal states, sensors, heater and drift for the nominal programme ---
d = np.load(SIM + "P1_nominal.npz")
t = d["t"] / 60
fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.4), sharex=True,
                       gridspec_kw={"height_ratios": [1.3, 1, 0.6, 1.2]})
ax[0].plot(t, d["setpoint"], "k--", lw=1, label="setpoint")
for i, nm in enumerate(d["nodes"]):
    ax[0].plot(t, d["temps"][:, i], color=NODE_COLORS[i], lw=1.4, label=str(nm))
ax[0].set_ylabel("node temperature (°C)")
ax[0].legend(frameon=False, fontsize=7, ncol=4)
for i, nm in enumerate(d["sensor_names"]):
    ax[1].plot(t, d["sensors"][:, i], lw=0.8, label=str(nm))
ax[1].set_ylabel("virtual sensors (°C)")
ax[1].legend(frameon=False, fontsize=7, ncol=2)
ax[2].plot(t, d["power"], color="#d94f2b", lw=0.8)
ax[2].set_ylabel("heater (W)")
for i, lab in enumerate(["x", "y", "z"]):
    ax[3].plot(t, d["drift"][:, i], color=AX_COLORS[i], lw=1.5, label=lab)
ax[3].set_ylabel("tip–sample drift (nm)")
ax[3].set_xlabel("time (min)")
ax[3].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT + "/f1_twin_P1.png", dpi=200)
plt.close(fig)

# --- figure 2: reference vs distorted scans ---
sc = np.load("outputs/scans/scans.npz")
info = json.load(open("outputs/scans/scans.json"))
imgs = [sc["ref"]] + list(sc["images"])
titles = ["reference"] + ["%s (t = %.0f min)" % (r["label"], r["start_min"]) for r in info]
fig, ax = plt.subplots(2, 3, figsize=(7.2, 5.0))
ext = [0, 2, 0, 2]
for i in range(6):
    a = ax.flat[i]
    a.imshow(imgs[i], cmap="afmhot", origin="lower", extent=ext, vmin=np.percentile(imgs[i], 1),
             vmax=np.percentile(imgs[i], 99.5))
    a.set_title(titles[i], fontsize=8)
    a.set_xticks([0, 1, 2])
    a.set_yticks([0, 1, 2])
    if i > 0:
        r = info[i - 1]
        a.text(0.03, 0.03, "in-frame Δx %.0f, Δy %.0f nm\nscale %+.1f %%" % (
            r["drift_change_in_frame_nm"][0], r["drift_change_in_frame_nm"][1], r["scale_error_pct"]),
            transform=a.transAxes, fontsize=6.5, color="w")
ax[1, 0].set_xlabel("x (µm)")
ax[1, 0].set_ylabel("y (µm)")
fig.tight_layout()
fig.savefig(OUT + "/f2_scans.png", dpi=200)
plt.close(fig)

# --- figure 3: heating rate, hold length, held-out programme and repeated cycles ---
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
runs = [("V_rate2", "2 K/min", "#9ecae1"), ("P1_nominal", "5 K/min (P1)", "#2a78c8"),
        ("V_rate10", "10 K/min", "#08306b"), ("V_hold10", "5 K/min, 10 min hold", "#d9822b"),
        ("P2_heldout", "P2 held-out", "#3a9e5f")]
for name, lab, col in runs:
    e = np.load(SIM + name + ".npz")
    ax[0].plot(e["t"] / 60, np.hypot(e["drift"][:, 0], e["drift"][:, 1]), color=col, lw=1.4, label=lab)
ax[0].set_xlabel("time (min)")
ax[0].set_ylabel("lateral drift |(x, y)| (nm)")
ax[0].legend(frameon=False, fontsize=6.5)
e = np.load(SIM + "P1x3_repeat.npz")
sp = e["setpoint"]
rises = np.nonzero(np.diff((sp > 25.0 + 1e-9).astype(int)) == 1)[0]
L = rises[1] - rises[0]
for c, col in zip(range(3), ["#d94f2b", "#2a78c8", "#3a9e5f"]):
    seg = e["drift"][rises[c]:rises[c] + L, 0]
    ax[1].plot(np.arange(len(seg)) / 60, seg, color=col, lw=1.6 if c else 2.4,
               ls="-" if c < 2 else "--", label="cycle %d" % (c + 1))
ax[1].set_xlabel("time in cycle (min)")
ax[1].set_ylabel("x drift (nm)")
ax[1].legend(frameon=False, fontsize=7)
ax[1].set_title("first cycle leaves a 147 nm clamp-slip offset", fontsize=8)
fig.tight_layout()
fig.savefig(OUT + "/f3_programmes.png", dpi=200)
plt.close(fig)

# --- figure 4: estimating hidden drift on the held-out programme ---
es = np.load("outputs/estimate_P2.npz")
rep = json.load(open("outputs/estimate.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
tt = es["t"] / 60
ax[0].plot(tt, es["truth"][:, 0], "k", lw=2.2, label="true x drift")
ax[0].plot(tt, es["uncalibrated_twin_+_sensors_(Kalman)"][:, 0], color="#bdbdbd", lw=1.2,
           label="uncalibrated twin (±20 % params)")
ax[0].plot(tt, es["sensor_regression"][:, 0], color="#2a78c8", lw=1.2, label="sensor regression (fit on P1)")
ax[0].plot(tt, es["sensor_regression_+_1_drift_fix_per_frame"][:, 0], color="#d9822b", lw=1.2, ls="--",
           label="+ one drift fix per frame")
ax[0].set_xlabel("time (min), programme P2")
ax[0].set_ylabel("x drift (nm)")
ax[0].legend(frameon=False, fontsize=6.5)
names = ["no correction", "uncalibrated twin + sensors (Kalman)", "sensor regression",
         "sensor regression + 1 drift fix per frame"]
short = ["none", "uncal. twin", "regression", "regr. + fix"]
vals = np.array([rep["estimates"][k]["rmse_all_nm"] for k in names])
for i in range(3):
    ax[1].bar(np.arange(4) + (i - 1) * 0.27, vals[:, i], 0.25, color=AX_COLORS[i], label="xyz"[i])
ax[1].set_yscale("log")
ax[1].set_xticks(np.arange(4))
ax[1].set_xticklabels(short, rotation=20, ha="right")
ax[1].set_ylabel("RMSE on P2 (nm)")
ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(OUT + "/f4_estimation.png", dpi=200)
plt.close(fig)
print("saved figures")
