import json
import numpy as np
import cv2

# --- settings ---
D = "data/"
OUT = "results/registration.json"
AFM_UM = (20.0, 10.0)          # topo scan size x, y (um)
PL_PIX_UM = 45.0 / 90.0        # raw PL pixel size (um), from Zenodo description
SIGMAS_UM = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]   # PSF sigma candidates
ANGLES = np.arange(0.0, 360.0, 1.0)
UPS = 4                        # work at PL_PIX/UPS to resolve sub-pixel shifts

# --- load and plane-flatten topography ---
topo = np.load(D + "topo.npy").astype(np.float64)
ny, nx = topo.shape
yy, xx = np.mgrid[0:ny, 0:nx]
A = np.c_[xx.ravel(), yy.ravel(), np.ones(xx.size)]
coef = np.linalg.lstsq(A, topo.ravel(), rcond=None)[0]
topo_f = topo - (A @ coef).reshape(ny, nx)
raw = np.loadtxt(D + "PL_brightness_raw.txt")

# --- common working grid: PL pixel / UPS ---
work_um = PL_PIX_UM / UPS
tw = int(round(AFM_UM[0] / work_um))
th = int(round(AFM_UM[1] / work_um))
topo_w = cv2.resize(topo_f, (tw, th), interpolation=cv2.INTER_AREA)
raw_w = cv2.resize(raw, (raw.shape[1] * UPS, raw.shape[0] * UPS),
                   interpolation=cv2.INTER_CUBIC).astype(np.float32)
centre = (raw_w.shape[1] / 2.0, raw_w.shape[0] / 2.0)

# --- coarse search: flip x angle x PSF; template = blurred topography ---
best = {"score": -2.0}
for sig in SIGMAS_UM:
    tmpl = topo_w.copy()
    if sig > 0:
        tmpl = cv2.GaussianBlur(tmpl, (0, 0), sig / work_um)
    tmpl = tmpl.astype(np.float32)
    for flip in [0, 1]:
        src = raw_w[:, ::-1].copy() if flip else raw_w
        for ang in ANGLES:
            M = cv2.getRotationMatrix2D(centre, float(ang), 1.0)
            rot = cv2.warpAffine(src, M, (src.shape[1], src.shape[0]),
                                 flags=cv2.INTER_LINEAR, borderValue=np.nan)
            rot = np.nan_to_num(rot, nan=float(np.nanmean(raw_w)))
            res = cv2.matchTemplate(rot, tmpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx > best["score"]:
                best = {"score": float(mx), "sigma_um": sig, "flip": flip,
                        "angle": float(ang), "loc": [int(loc[0]), int(loc[1])]}
    print("sigma", sig, "best so far", best)

# --- fine angle search around the coarse optimum, same sigma and flip ---
sig = best["sigma_um"]
tmpl = topo_w.copy()
if sig > 0:
    tmpl = cv2.GaussianBlur(tmpl, (0, 0), sig / work_um)
tmpl = tmpl.astype(np.float32)
src = raw_w[:, ::-1].copy() if best["flip"] else raw_w
for ang in np.arange(best["angle"] - 1.5, best["angle"] + 1.51, 0.1):
    for scl in [0.94, 0.97, 1.0, 1.03, 1.06]:
        M = cv2.getRotationMatrix2D(centre, float(ang), float(scl))
        rot = cv2.warpAffine(src, M, (src.shape[1], src.shape[0]),
                             flags=cv2.INTER_LINEAR, borderValue=np.nan)
        rot = np.nan_to_num(rot, nan=float(np.nanmean(raw_w)))
        res = cv2.matchTemplate(rot, tmpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best["score"]:
            best.update({"score": float(mx), "angle": float(ang), "scale": scl,
                         "loc": [int(loc[0]), int(loc[1])]})
best.setdefault("scale", 1.0)

# --- runner-up check: best score with the opposite flip (is the answer unique?) ---
other = -2.0
src2 = raw_w if best["flip"] else raw_w[:, ::-1].copy()
for ang in ANGLES:
    M = cv2.getRotationMatrix2D(centre, float(ang), 1.0)
    rot = cv2.warpAffine(src2, M, (src2.shape[1], src2.shape[0]), borderValue=np.nan)
    rot = np.nan_to_num(rot, nan=float(np.nanmean(raw_w)))
    other = max(other, float(cv2.matchTemplate(rot, tmpl, cv2.TM_CCOEFF_NORMED).max()))
best["opposite_flip_best"] = other

# --- save everything needed to rebuild the warp ---
best.update({"UPS": UPS, "work_um": work_um, "work_shape": [th, tw],
             "raw_w_shape": list(raw_w.shape), "centre": list(centre)})
json.dump(best, open(OUT, "w"), indent=1)
print(json.dumps(best, indent=1))
