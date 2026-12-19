import sys
import csv
import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

# --- settings ---
ROOT = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/features.csv"
STAGE_SIGN = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
N_USE = int(sys.argv[4]) if len(sys.argv) > 4 else 5      # frames used (to test how few decide)
UPSAMPLE = 20          # phase-correlation sub-pixel factor
EDGE = 10              # px ignored at the edges (registration borders)
SMOOTH = 1.0           # px, smoothing before registration
SPOT_SIGMA = 1.5       # px, smoothing that picks up small dead or bright spots
N_RAD = 24             # radial bins of the power spectrum

# --- loop over every case ---
rows = list(csv.DictReader(open(ROOT + "/cases.csv")))
out = []
for r in rows:
    d = np.load(ROOT + "/" + r["file"])
    F = d["frames"][:N_USE].astype(float)
    st = STAGE_SIGN * d["stage_nm"][:N_USE] * 10.0 / float(r["pixel_A"])   # logged stage in px (x, y)
    n, h, w = F.shape
    sl = (slice(EDGE, h - EDGE), slice(EDGE, w - EDGE))

    # --- 1. residual shift after undoing the logged stage move (unlogged drift) ---
    # convention (checked on dev 'sample' cases): frame k moves onto frame 0 by +(stage_y, stage_x)
    exp = st[:, ::-1] - st[0, ::-1]
    sm = np.array([ndi.gaussian_filter(f, SMOOTH) for f in F])
    resid = []
    for k in range(n):
        moved = ndi.shift(sm[k], exp[k], order=3, mode="nearest")
        s_, err, _ = phase_cross_correlation(sm[0][sl], moved[sl], upsample_factor=UPSAMPLE,
                                             normalization=None)
        resid.append(s_)
    resid = np.array(resid)
    rstep = np.hypot(*np.diff(resid, axis=0).T)
    drift_max = float(np.hypot(*resid.T).max())
    drift_step_med = float(np.median(rstep))

    # --- 2. step residuals in detector coordinates: frame k minus frame k-1 moved onto it ---
    zmaps = []
    for k in range(1, n):
        prev = ndi.shift(F[k - 1], exp[k - 1] - exp[k], order=3, mode="nearest")
        prev = prev * F[k].mean() / prev.mean()
        z = (F[k] - prev) / np.sqrt(np.maximum(F[k] + prev, 1.0))
        zmaps.append(z[sl])
    zmaps = np.array(zmaps)
    scale = 1.4826 * np.median(np.abs(zmaps - np.median(zmaps))) + 1e-9
    zn = zmaps / scale
    pix_max = float(np.abs(zn).max())
    spot = np.array([ndi.gaussian_filter(z, SPOT_SIGMA) for z in zn])
    spot_sd = np.std(spot) + 1e-9
    spot_max = float(np.abs(spot).max() / spot_sd)
    col_max = 0.0
    for axis in (1, 2):
        prof = zn.mean(axis=axis)                           # per step, mean along a column / row
        prof = prof - np.median(prof, axis=1, keepdims=True)
        sd = 1.4826 * np.median(np.abs(prof)) + 1e-9
        col_max = max(col_max, float(np.abs(prof).max() / sd))
    # how much the strongest step stands out from the others (a defect appears once)
    step_rms = np.sqrt((zn ** 2).mean(axis=(1, 2)))
    step_ratio = float(step_rms.max() / np.median(step_rms))

    # --- 3. power spectrum change (focus or astigmatism step); translation does not change it ---
    win = np.outer(np.hanning(h), np.hanning(w))
    yy, xx = np.indices((h, w))
    rr = np.hypot(yy - h // 2, xx - w // 2)
    th = np.arctan2(yy - h // 2, xx - w // 2)
    rb = np.minimum((rr / (h / 2) * N_RAD).astype(int), N_RAD)
    band = (rr > h * 0.06) & (rr < h * 0.42)
    radial = []
    aniso = []
    for k in range(n):
        f = F[k] / F[k].mean()
        ps = np.abs(np.fft.fftshift(np.fft.fft2((f - 1.0) * win))) ** 2
        prof = ndi.mean(ps, rb, index=np.arange(1, N_RAD))
        radial.append(np.log(prof + 1e-12))
        c2 = np.sum(ps[band] * np.cos(2 * th[band])) / ps[band].sum()
        s2 = np.sum(ps[band] * np.sin(2 * th[band])) / ps[band].sum()
        aniso.append([c2, s2])
    radial = np.array(radial)
    aniso = np.array(aniso)
    dspec = np.array([np.sqrt(np.mean((radial[k + 1] - radial[k]) ** 2)) for k in range(n - 1)])
    dani = np.array([np.hypot(*(aniso[k + 1] - aniso[k])) for k in range(n - 1)])
    spec_ratio = float(dspec.max() / (np.median(dspec) + 1e-9))
    ani_ratio = float(dani.max() / (np.median(dani) + 1e-9))
    spec_end = float(np.sqrt(np.mean((radial[-1] - radial[0]) ** 2)))

    # --- 4. contrast trend (damage keeps going, a step stops) ---
    contrast = np.array([np.std(ndi.gaussian_filter(f, 1.5)) / f.mean() for f in F])
    ctr = contrast / contrast[0]

    out.append({
        "case": r["case"], "specimen": r["specimen"], "kV": r["kV"],
        "dose": r["dose_e_per_A2_per_s"], "counts": r["counts_per_px"],
        "drift_max": round(drift_max, 3), "drift_step_med": round(drift_step_med, 3),
        "pix_max": round(pix_max, 2), "spot_max": round(spot_max, 2), "col_max": round(col_max, 2),
        "step_ratio": round(step_ratio, 3),
        "spec_ratio": round(spec_ratio, 3), "ani_ratio": round(ani_ratio, 3),
        "spec_end": round(spec_end, 4), "ani_end": round(float(np.hypot(*(aniso[-1] - aniso[0]))), 4),
        "contrast_end": round(float(ctr[-1]), 4),
        "spec_step": int(np.argmax(dspec)) + 1, "defect_step": int(np.argmax(step_rms)) + 1,
    })

# --- save ---
with open(OUT, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0]))
    wr.writeheader()
    wr.writerows(out)
print("wrote", OUT, len(out), "cases")
