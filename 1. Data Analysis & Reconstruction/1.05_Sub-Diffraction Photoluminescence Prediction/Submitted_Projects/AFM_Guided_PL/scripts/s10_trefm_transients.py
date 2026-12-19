import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
D = "data/"
R = "results/"
FIG = "fig/f09_trefm_transients.png"
SRC = "instfreq_bin5_3000_25000.npy"   # made from instfreq.npy: samples 3000-25000, 5x binned
I0, BIN, TRIG, FS = 3000, 5, 4000, 1e7  # first raw sample, bin, trigger sample, 10 MHz
PRE_US = (-90.0, -30.0)       # baseline window (before the filter ringing)
DIP_US = (0.0, 40.0)          # where the fast dip minimum sits
REC_END_US = 1950.0           # end of the recovery fit (light switches off near 2000 us)
REC_BIN = 4                   # extra binning for the recovery fit
TAUS = np.geomspace(100.0, 1200.0, 160)
BETAS = np.linspace(0.5, 1.6, 45)
CHUNK = 1024

# --- load and time axis (us after trigger) ---
a = np.load(D + SRC).astype(np.float64)
ny, nx, nt = a.shape
t_us = ((np.arange(nt) * BIN + I0 + (BIN - 1) / 2.0) - TRIG) / FS * 1e6
Y = a.reshape(-1, nt)
npx = Y.shape[0]

# --- baseline, dip depth, dip time (parabolic refinement) ---
pre = (t_us >= PRE_US[0]) & (t_us <= PRE_US[1])
base = Y[:, pre].mean(1)
noise = Y[:, pre].std(1)
dsel = np.where((t_us >= DIP_US[0]) & (t_us <= DIP_US[1]))[0]
k = dsel[np.argmin(Y[:, dsel], 1)]
k = np.clip(k, 1, nt - 2)
ym = Y[np.arange(npx), k - 1]
y0 = Y[np.arange(npx), k]
yp = Y[np.arange(npx), k + 1]
den = ym - 2 * y0 + yp
off = np.where(np.abs(den) > 1e-9, 0.5 * (ym - yp) / den, 0.0)
off = np.clip(off, -1, 1)
dt_us = t_us[1] - t_us[0]
t_dip = t_us[k] + off * dt_us
f_dip = y0 - 0.25 * (ym - yp) * off
depth = base - f_dip                    # Hz, positive

# --- recovery: f(t) = c0 + c1 * exp(-((t - t_ref)/tau)^beta), t_ref = 15 us (common start) ---
t_ref = 15.0
rsel = (t_us >= t_ref) & (t_us <= REC_END_US)
tr = t_us[rsel]
nr = len(tr) // REC_BIN * REC_BIN
tr = tr[:nr].reshape(-1, REC_BIN).mean(1) - t_ref
Yr = Y[:, rsel][:, :nr].reshape(npx, -1, REC_BIN).mean(2)
n = len(tr)
grid_tau = []
grid_beta = []
basis = []
for tau in TAUS:
    for beta in BETAS:
        grid_tau.append(tau)
        grid_beta.append(beta)
        basis.append(np.exp(-(tr / tau) ** beta))
Bm = np.array(basis).T                   # n x G
grid_tau = np.array(grid_tau)
grid_beta = np.array(grid_beta)
Sb = Bm.sum(0)
Sbb = (Bm ** 2).sum(0)
det = n * Sbb - Sb ** 2
best_sse = np.full(npx, np.inf)
best_g = np.zeros(npx, int)
best_c0 = np.zeros(npx)
best_c1 = np.zeros(npx)
for s in range(0, npx, CHUNK):
    Yc = Yr[s:s + CHUNK]
    Sy = Yc.sum(1)[:, None]
    Syy = (Yc ** 2).sum(1)[:, None]
    Syb = Yc @ Bm
    c1 = (n * Syb - Sy * Sb) / det
    c0 = (Sy - c1 * Sb) / n
    sse = Syy - 2 * c0 * Sy - 2 * c1 * Syb + n * c0 ** 2 + 2 * c0 * c1 * Sb + c1 ** 2 * Sbb
    g = np.argmin(sse, 1)
    rows = np.arange(len(g))
    best_sse[s:s + CHUNK] = sse[rows, g]
    best_g[s:s + CHUNK] = g
    best_c0[s:s + CHUNK] = c0[rows, g]
    best_c1[s:s + CHUNK] = c1[rows, g]
tau_slow = grid_tau[best_g]
beta_slow = grid_beta[best_g]
r2_rec = 1 - best_sse / ((Yr - Yr.mean(1, keepdims=True)) ** 2).sum(1)
f_inf = best_c0                           # level the recovery tends to (Hz)
resid_shift = base - f_inf                # light-on shift left after recovery (Hz)
print("pixels", npx, "| recovery fit R2 median %.3f" % np.median(r2_rec))
print("tau_slow us: median %.0f, 10-90%% %.0f-%.0f" % tuple(np.percentile(tau_slow, [50, 10, 90])))
print("beta_slow median %.2f | at grid edge: %.1f%% tau, %.1f%% beta"
      % (np.median(beta_slow), 100 * np.mean((tau_slow == TAUS[0]) | (tau_slow == TAUS[-1])),
         100 * np.mean((beta_slow == BETAS[0]) | (beta_slow == BETAS[-1]))))
print("depth Hz median %.2f, t_dip us median %.1f, noise Hz median %.2f"
      % (np.median(depth), np.median(t_dip), np.median(noise)))

# --- compare with the provided tfp map ---
tfp = np.load(D + "tfp.npy").ravel() * 1e6
for name, v in [("t_dip", t_dip), ("depth", depth), ("tau_slow", np.log(tau_slow)),
                ("resid_shift", resid_shift)]:
    print("corr(%s, tfp) = %.2f" % (name, np.corrcoef(v, tfp)[0, 1]))

# --- save maps ---
maps = {"trefm_depth_hz": depth, "trefm_tdip_us": t_dip, "trefm_tau_slow_us": tau_slow,
        "trefm_beta_slow": beta_slow, "trefm_resid_shift_hz": resid_shift,
        "trefm_r2_rec": r2_rec, "trefm_noise_hz": noise}
out = {}
for kk, v in maps.items():
    out[kk] = v.reshape(ny, nx)
np.savez(R + "trefm_transient_maps.npz", t_us=t_us, mean_trace=Y.mean(0), **out)

# --- figure: mean trace with fit, and maps ---
fig = plt.figure(figsize=(20, 8))
ax = fig.add_subplot(2, 3, 1)
mt = Y.mean(0)
ax.plot(t_us, mt, color="k", lw=1)
gi = int(np.median(best_g))
mf = Yr.mean(0)
cc1 = np.polyfit(Bm[:, gi], mf, 1)
ax.plot(tr + t_ref, np.polyval(cc1, Bm[:, gi]), "r--", lw=2,
        label="stretched-exp recovery, tau=%.0f us, beta=%.2f" % (grid_tau[gi], grid_beta[gi]))
ax.set_xlabel("time after light on (us)")
ax.set_ylabel("instantaneous frequency shift (Hz)")
ax.set_title("trEFM transient, mean of 8192 pixels")
ax.legend(fontsize=8)
show = [("dip depth (Hz)", depth), ("dip time (us)", t_dip),
        ("tau_slow (us, log)", np.log10(tau_slow)), ("beta_slow", beta_slow),
        ("residual shift after recovery (Hz)", resid_shift)]
for j, (title, v) in enumerate(show):
    ax = fig.add_subplot(2, 3, j + 2)
    img = v.reshape(ny, nx)
    lo, hi = np.percentile(img, [2, 98])
    im = ax.imshow(img, origin="lower", extent=[0, 20, 0, 10], vmin=lo, vmax=hi, cmap="viridis")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(FIG, dpi=80)
print("saved", FIG)
