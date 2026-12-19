# Part A: defocus and two-fold astigmatism from one TEM image, by fitting the Thon rings.
# 1) Power spectrum (Hann window, mildly smoothed), flattened: the log spectrum minus its smooth radial
#    trend, so only the ring oscillation is left.
# 2) Defocus in 18 angular sectors: the 1-D ring pattern of each sector is matched to -cos(2 chi)
#    on a fine defocus grid. The sector defoci follow df + A1 cos 2(theta - theta_A), which gives a
#    first guess of astigmatism and axis by least squares.
# 3) Joint 2-D refinement of (df, A1, theta_A) on the whole flattened spectrum: pattern search on the
#    correlation with -cos(2 chi(k, theta)).
# Usage: python s02_ctf_fit.py ROOT OUT.csv      (ROOT holds cases.csv)
import csv
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# --- settings ---
ROOT = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/ctf_challenge.csv"
SMOOTH_PS = 1.0            # px, smoothing of the power spectrum
TREND_SIGMA = 6.0          # px along k, smoothing that defines the radial trend
K_MIN = 0.03               # 1/A, below this the spectrum is mostly low-frequency contrast
K_MAX = 0.30               # 1/A, above this rings are washed out by the envelopes
N_SECTORS = 18
DF_GRID = np.arange(-220.0, 30.01, 0.5)      # nm
STEPS = [2.0, 2.0, 10.0, 0.1]                # initial pattern-search steps: df nm, A1 nm, axis deg, phase rad
MIN_STEPS = [0.05, 0.05, 0.25, 0.005]
PHASE0 = 0.0               # rad, amplitude-contrast phase (fit tested, not used: it lowered the score)
SPOT_CLIP = 3.0            # clip bright lattice spots (in sd of the flattened spectrum)
SIGN_CHI = 1.0             # convention checked on the synthetic cases (see README)
GRID_DF = 40.0             # nm, half-width of the coarse 2-D grid around the sector defocus
A1_MAX = 46.0              # nm
N_STARTS = 3               # best grid points refined

cases = [c for c in csv.DictReader(open(ROOT + "/cases.csv")) if c["part"] == "ctf"]
rows = []
for c in cases:
    img = np.load(ROOT + "/" + c["file"])["image"].astype(np.float64)
    n = img.shape[0]
    pix = float(c["pixel_A"])
    kv = float(c["kV"]) * 1e3
    lam = 12.2643 / np.sqrt(kv * (1 + 0.97845e-6 * kv))       # A
    cs = float(c["Cs_mm"]) * 1e7                             # A

    # --- flattened power spectrum ---
    a = img - img.mean()
    win = np.outer(np.hanning(n), np.hanning(n))
    ps = np.abs(np.fft.fftshift(np.fft.fft2(a * win))) ** 2
    ps = gaussian_filter(ps, SMOOTH_PS)
    lps = np.log(ps + 1e-12)
    yy, xx = np.indices(ps.shape)
    ky = (yy - n // 2) / (n * pix)
    kx = (xx - n // 2) / (n * pix)
    k = np.hypot(kx, ky)
    th = np.arctan2(ky, kx)
    rpx = np.hypot(yy - n // 2, xx - n // 2)
    ri = rpx.astype(int)
    rad = np.bincount(ri.ravel(), lps.ravel()) / np.maximum(np.bincount(ri.ravel()), 1)
    trend = gaussian_filter1d(rad, TREND_SIGMA)
    flat = lps - np.interp(rpx, np.arange(len(trend)), trend)
    use = (k > K_MIN) & (k < K_MAX)
    sd = flat[use].std()
    flat = np.clip(flat, -SPOT_CLIP * sd, SPOT_CLIP * sd)
    kk = k[use]
    tt = th[use]
    ff = flat[use] - flat[use].mean()

    # --- defocus per angular sector ---
    sec_df = []
    sec_th = []
    for s in range(N_SECTORS):
        t0 = -np.pi / 2 + s * np.pi / N_SECTORS
        d = (tt - t0) % np.pi
        m = d < np.pi / N_SECTORS
        if m.sum() < 50:
            continue
        k2 = kk[m] ** 2
        k4 = kk[m] ** 4
        f = ff[m]
        best = None
        for df in DF_GRID:
            chi = SIGN_CHI * np.pi * lam * df * 10 * k2 + 0.5 * np.pi * cs * lam ** 3 * k4
            mod = -np.cos(2 * chi)
            r = float(np.dot(f, mod - mod.mean()) / (np.linalg.norm(mod - mod.mean()) + 1e-12))
            if best is None or r > best[0]:
                best = (r, df)
        sec_df.append(best[1])
        sec_th.append(t0 + np.pi / (2 * N_SECTORS))
    sec_df = np.array(sec_df)
    sec_th = np.array(sec_th)
    # robust least squares for df + p cos 2t + q sin 2t
    A = np.c_[np.ones(len(sec_th)), np.cos(2 * sec_th), np.sin(2 * sec_th)]
    w = np.ones(len(sec_th))
    for it in range(5):
        coef = np.linalg.lstsq(A * w[:, None], sec_df * w, rcond=None)[0]
        res = sec_df - A @ coef
        s_ = 1.4826 * np.median(np.abs(res)) + 1e-6
        w = 1 / np.maximum(1, np.abs(res) / (2.5 * s_))
    x = np.array([coef[0], np.hypot(coef[1], coef[2]), np.degrees(np.arctan2(coef[2], coef[1]) / 2)])

    # --- coarse 2-D grid around the sector result: avoids the trade-off between a wrong defocus
    #     and a large astigmatism, which can fit the rings almost as well ---
    k2 = kk ** 2
    k4 = kk ** 4
    c2 = np.cos(2 * tt)
    s2 = np.sin(2 * tt)
    base = 0.5 * np.pi * cs * lam ** 3 * k4
    grid = []
    for df0 in np.arange(x[0] - GRID_DF, x[0] + GRID_DF + 0.01, 2.0):
        for a1 in np.arange(0.0, A1_MAX + 0.01, 2.0):
            for angd in np.arange(0.0, 180.0, 10.0):
                ar = np.radians(angd)
                dfa = df0 + a1 * (c2 * np.cos(2 * ar) + s2 * np.sin(2 * ar))
                mod = -np.cos(2 * (SIGN_CHI * np.pi * lam * dfa * 10 * k2 + base))
                mod = mod - mod.mean()
                grid.append((float(np.dot(ff, mod) / (np.linalg.norm(mod) + 1e-12)), df0, a1, angd))
    grid.sort(key=lambda g: -g[0])
    starts = [np.array(list(g[1:]) + [PHASE0], float) for g in grid[:N_STARTS]] + [np.r_[x, PHASE0]]

    # --- joint refinement from each start: pattern search on the full 2-D correlation ---
    overall = None
    for x0 in starts:
        step = np.array(STEPS, float)
        best = None
        cands = [x0]
        while True:
            scores = []
            for cnd in cands:
                dfa = cnd[0] + cnd[1] * np.cos(2 * (tt - np.radians(cnd[2])))
                # cnd[3]: amplitude-contrast phase, the rings follow sin^2(chi - phase)
                mod = -np.cos(2 * (SIGN_CHI * np.pi * lam * dfa * 10 * k2 + base - cnd[3]))
                mod = mod - mod.mean()
                scores.append(float(np.dot(ff, mod) / (np.linalg.norm(mod) + 1e-12)))
            j = int(np.argmax(scores))
            if best is None or scores[j] > best[0] + 1e-9:
                best = (scores[j], cands[j].copy())
            else:
                step = step * 0.5
                if np.all(step < MIN_STEPS):
                    break
            xb = best[1]
            cands = []
            for d in range(3):
                for sg in (1.0, -1.0):
                    cnd = xb.copy()
                    cnd[d] += sg * step[d]
                    cands.append(cnd)
        if overall is None or best[0] > overall[0]:
            overall = best
    best = overall
    df, a1, ang, phase = best[1]
    if a1 < 0:
        a1 = -a1
        ang = ang + 90
    rows.append({"case": c["case"], "defocus_nm": round(float(df), 3), "astigmatism_nm": round(float(a1), 3),
                 "astigmatism_deg": round(float(ang % 180), 2), "specimen": "", "a_A": "",
                 "fit_corr": round(best[0] / (np.linalg.norm(ff) + 1e-12), 4),
                 "phase_rad": round(float(phase), 3)})

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("wrote", OUT, len(rows), "cases")
