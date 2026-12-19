import json
import numpy as np
from scipy.special import gamma
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
D = "data/"
R = "results/"
FIG = "fig/f07_trpl.png"
NAMES = ["peak1", "peak2", "peak3", "valley1", "valley2", "valley3"]
# Zenodo table: ROI (row, col) of regions A..F; peaks 1-3 -> A,B,C ; valleys 1-3 -> D,E,F
ROI_RC = {"peak1": (11, 12), "peak2": (11, 24), "peak3": (14, 32),
          "valley1": (14, 14), "valley2": (4, 17), "valley3": (8, 31)}
ROI_SHAPE = (22, 40)
ROI_OFFSET = (2, 1)       # (rows, cols) shift found in s04 between provided ROI and our registration
BG_BINS = (20, 140)       # pre-pulse bins used for background
FIT_NS = 300.0            # fit window after the peak
TAUS = np.geomspace(1.0, 500.0, 400)
BETAS = np.linspace(0.3, 1.0, 71)

# --- load maps for local context ---
m3 = np.load(R + "recon_M3_all_features_GP.npz")
fw = np.load(R + "forward.npz")
topo_f = fw["topo_f"]
tfp = np.load(D + "tfp.npy")
ny, nx = topo_f.shape

rows = []
traces = {}
for name in NAMES:
    # --- trace on its own time axis: column 0 is time in ps ---
    d = np.loadtxt(D + name + "_640nm_histogram_data.txt")
    t_ns = d[:, 0] / 1000.0
    c = d[:, 1].astype(np.float64)
    bg = c[BG_BINS[0]:BG_BINS[1]].mean()
    i0 = int(np.argmax(c))
    sel = (t_ns >= t_ns[i0]) & (t_ns <= t_ns[i0] + FIT_NS)
    tt = t_ns[sel] - t_ns[i0]
    yy = np.clip(c[sel] - bg, 0, None)
    w = 1.0 / np.maximum(c[sel], 1.0)            # Poisson weights

    # --- stretched exponential by grid search; amplitude solved in closed form ---
    T, B = np.meshgrid(TAUS, BETAS, indexing="ij")
    basis = np.exp(-(tt[None, None, :] / T[..., None]) ** B[..., None])
    amp = (basis * yy * w).sum(-1) / (basis ** 2 * w).sum(-1)
    sse = ((yy - amp[..., None] * basis) ** 2 * w).sum(-1)
    k = np.unravel_index(np.argmin(sse), sse.shape)
    tau, beta = TAUS[k[0]], BETAS[k[1]]
    tau_avg = tau / beta * gamma(1.0 / beta)
    # 1/e time directly from data as a model-free check
    norm = yy / yy[:5].mean()
    t1e = float(tt[np.argmax(norm < np.exp(-1))])

    # --- location in AFM frame: ROI grid + registration offset ---
    r_, c_ = ROI_RC[name]
    xr = (c_ + ROI_OFFSET[1] + 0.5) * 20.0 / ROI_SHAPE[1]
    yr = (r_ + ROI_OFFSET[0] + 0.5) * 10.0 / ROI_SHAPE[0]
    ix = min(int(xr / 20.0 * nx), nx - 1)
    iy = min(int(yr / 10.0 * ny), ny - 1)
    win = (slice(max(iy - 1, 0), iy + 2), slice(max(ix - 1, 0), ix + 2))
    rows.append({"trace": name, "tau_ns": float(tau), "beta": float(beta),
                 "tau_avg_ns": float(tau_avg), "t_1e_ns": t1e,
                 "x_um": xr, "y_um": yr,
                 "topo_nm": float(topo_f[win].mean() * 1e9),
                 "tfp_us": float(tfp[win].mean() * 1e6),
                 "pl_M3": float(m3["Xmean"][win].mean()),
                 "peak_counts": float(c.max()), "bg": float(bg)})
    traces[name] = (tt, norm, amp[k] / yy[:5].mean(), tau, beta)
    print("%-8s tau=%6.1f ns beta=%.2f <tau>=%6.1f ns t1/e=%5.1f ns  topo=%6.1f nm  "
          "tfp=%6.2f us  PL_M3=%.0f" % (name, tau, beta, tau_avg, t1e, rows[-1]["topo_nm"],
                                       rows[-1]["tfp_us"], rows[-1]["pl_M3"]))

# --- what the helper notebook's time axis would have given (for the record) ---
d = np.loadtxt(D + "peak1_640nm_histogram_data.txt")
helper_dt = 2500.0 / (d.shape[0] - 2158)
true_dt = (d[1, 0] - d[0, 0]) / 1000.0
print("helper time step %.3f ns vs file time step %.3f ns -> factor %.2f"
      % (helper_dt, true_dt, helper_dt / true_dt))

json.dump({"rows": rows, "helper_dt_ns": helper_dt, "true_dt_ns": true_dt},
          open(R + "trpl.json", "w"), indent=1)

# --- figure ---
fig, axs = plt.subplots(1, 3, figsize=(17, 4.4))
for name in NAMES:
    tt, nm, fitamp, tau, beta = traces[name]
    col = "tab:red" if name.startswith("peak") else "tab:blue"
    axs[0].semilogy(tt, np.clip(nm, 1e-3, None), color=col, alpha=0.5, lw=1)
    axs[0].semilogy(tt, fitamp * np.exp(-(tt / tau) ** beta), color=col, ls="--", lw=1)
axs[0].set_xlabel("time after peak (ns)")
axs[0].set_ylabel("norm. PL")
axs[0].set_ylim(1e-2, 1.5)
axs[0].set_title("TRPL: red = wrinkle peaks, blue = valleys")
tavg = np.array([r["tau_avg_ns"] for r in rows])
topo_v = np.array([r["topo_nm"] for r in rows])
plm = np.array([r["pl_M3"] for r in rows])
cols = ["tab:red"] * 3 + ["tab:blue"] * 3
axs[1].scatter(topo_v, tavg, c=cols, s=60)
axs[1].set_xlabel("local topography (nm)")
axs[1].set_ylabel("<tau> (ns)")
axs[1].set_title("Lifetime vs height")
axs[2].scatter(plm, tavg, c=cols, s=60)
axs[2].set_xlabel("M3 sub-diffraction PL at spot (counts)")
axs[2].set_ylabel("<tau> (ns)")
axs[2].set_title("Lifetime vs predicted PL")
for r in rows:
    axs[2].annotate(r["trace"], (r["pl_M3"], r["tau_avg_ns"]), fontsize=8)
fig.tight_layout()
fig.savefig(FIG, dpi=90)
print("saved", FIG)
