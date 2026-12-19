"""Figures for Tasks 1 and 3: IPT vs QMC features, real data vs best fit, correlation landscapes, fitted vs measured angle."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cascade_hunt.real import ridge, interval_features

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results/task3")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results/figures"); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GREY = "#2a6fdb", "#e8833a", "#2e9e6a", "#9a9a9a"


def windows(nu, r):
    return [(f["pin_start"], f["pin_end"]) for f in interval_features(nu, r) if f["pin_start"] is not None]


def map_panel(ax, nu, E, M, title, wins=None, color="w"):
    ax.pcolormesh(nu, E, M, shading="auto", cmap="magma", vmin=np.percentile(M, 2), vmax=np.percentile(M, 99.5))
    ax.set_title(title, fontsize=9.5); ax.set_xlabel("filling ν")
    for n in range(-3, 4):
        ax.axvline(n, color="w", lw=0.4, alpha=0.35)
    if wins:
        for a, b in wins:
            ax.plot([a, b], [E.max() - 3, E.max() - 3], color=color, lw=4, solid_capstyle="butt")


# ---------------------------------------------------------------- 4. the IPT bias, measured against CT-QMC
z = np.load(R / "maps_qmc_vs_th1.06_xi10_eps6.npz")
nu, E, Q, I = z["nu"], z["bias"], z["data"], z["ipt"]
rq, ri = ridge(Q, E), ridge(I, E)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
map_panel(ax[0], nu, E, Q, "CT-QMC reference (THF, 11.6 K; θ 1.05°, ε 6)", windows(nu, rq), GREEN)
map_panel(ax[1], nu, E, I, "IPT grid point θ 1.06°, ε 6, w0/w1 0.8 (same axes)", windows(nu, ri), ORANGE)
ax[0].set_ylabel("energy (meV)")
fq, fi = interval_features(nu, rq), interval_features(nu, ri)
labs = [f["interval"] for f in fq]
x = np.arange(len(labs)); w = 0.38
wq = [(f["pin_end"] - f["pin_start"]) if f["pin_start"] is not None else 0 for f in fq]
wi = [(f["pin_end"] - f["pin_start"]) if f["pin_start"] is not None else 0 for f in fi]
ax[2].bar(x - w / 2, wq, w, color=GREEN, label="CT-QMC"); ax[2].bar(x + w / 2, wi, w, color=ORANGE, label="IPT")
ax[2].set_xticks(x, labs, rotation=45, fontsize=8); ax[2].set_ylabel("pinned-window width (in ν)")
ax[2].set_title("IPT pins the peak at E_F over about half the filling range", fontsize=9.5)
ax[2].legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "fig4_ipt_vs_qmc.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 5. real data vs best IPT fit
panels = [("wong2020", "fig1c_low_res", "Wong 2020 (AA, 1.06° reported)"), ("oh2021", "fig1c", "Oh 2021 (AA, 1.13° reported)"),
          ("choi2021natphys", "fig4a", "Choi 2021 (AB, 1.06° reported)")]
avail = [p for p in panels if (R / f"task3_{p[0]}.json").exists()]
fig, ax = plt.subplots(len(avail), 2, figsize=(11, 3.4 * len(avail)), squeeze=False)
for k, (ds, panel, title) in enumerate(avail):
    rep = json.load(open(R / f"task3_{ds}.json")); z = np.load(R / f"maps_{ds}_{panel}.npz")
    t = rep["top"][0]
    map_panel(ax[k, 0], z["nu"], z["bias"], z["data"], f"{title}: data, background removed, fitted ν axis",
              windows(z["nu"], ridge(z["data"], z["bias"])), GREEN)
    map_panel(ax[k, 1], z["nu"], z["bias"], z["ipt"],
              f"best IPT: θ {t['theta']:.2f}°, ε {t['eps']:.0f}, w0/w1 {t['w0w1']} (corr {t['corr']:.2f})",
              windows(z["nu"], ridge(z["ipt"], z["bias"])), ORANGE)
    ax[k, 0].set_ylabel("bias (mV)")
plt.tight_layout(); plt.savefig(OUT / "fig5_real_vs_fit.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 6. correlation landscapes
thetas = [1.00, 1.02, 1.04, 1.06, 1.08, 1.10]; epss = list(range(4, 11)); ws = [0.7, 0.8, 0.9]
items = [("qmc", "CT-QMC reference")] + [(p[0], p[2].split(" (")[0]) for p in avail]
fig, ax = plt.subplots(len(items), 3, figsize=(11, 3.0 * len(items)), squeeze=False)
fig.subplots_adjust(hspace=0.55, wspace=0.3)
for k, (ds, title) in enumerate(items):
    rep = json.load(open(R / f"task3_{ds}.json"))
    vals = np.array([r["corr"] for r in rep["landscape"]]); vmin, vmax = np.percentile(vals, 20), vals.max()
    for j, wv in enumerate(ws):
        Z = np.full((len(epss), len(thetas)), np.nan)
        for r in rep["landscape"]:
            if abs(r["w0w1"] - wv) < 1e-6:
                Z[epss.index(int(r["eps"])), thetas.index(round(r["theta"], 2))] = r["corr"]
        im = ax[k, j].imshow(Z, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto",
                             extent=(0.99, 1.11, 3.5, 10.5))
        ax[k, j].set_title(f"{title} · w0/w1 {wv}", fontsize=9)
        ax[k, j].set_xlabel("θ (°)"); ax[k, j].set_ylabel("ε")
        t = rep["top"][0]
        if abs(t["w0w1"] - wv) < 1e-6:
            ax[k, j].plot(t["theta"], t["eps"], "r*", ms=12)
        if "twist_angle_measured" in rep and rep["twist_angle_measured"]:
            ax[k, j].axvline(rep["twist_angle_measured"], color="w", ls="--", lw=1)
    fig.colorbar(im, ax=ax[k, :].tolist(), shrink=0.8, label="correlation")
plt.savefig(OUT / "fig6_landscapes.png", dpi=150, bbox_inches="tight"); plt.close()

# ---------------------------------------------------------------- 7. fitted vs measured twist angle
fig, ax = plt.subplots(figsize=(6, 3.4))
rows = []
for ds, panel, title in avail:
    rep = json.load(open(R / f"task3_{ds}.json")); b = rep["bootstrap"]
    rows.append((title.split(" (")[0], b["theta_mean"], b["theta_sd"], rep["twist_angle_measured"]))
y = np.arange(len(rows))
for i, (n, m, s, meas) in enumerate(rows):
    ax.errorbar(m, i, xerr=s, fmt="o", color=BLUE, capsize=4, label="blind fit (bootstrap mean ± sd)" if i == 0 else None)
    ax.plot(meas, i, "D", color=ORANGE, label="reported by the authors" if i == 0 else None)
ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlabel("twist angle θ (°)"); ax.set_xlim(0.99, 1.15)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax.set_title("Twist angle from the spectra alone", fontsize=10); ax.set_ylim(-0.5, len(rows) - 0.5)
plt.tight_layout(); plt.savefig(OUT / "fig7_theta.png", dpi=150); plt.close()
print("ok", [a[0] for a in avail])
