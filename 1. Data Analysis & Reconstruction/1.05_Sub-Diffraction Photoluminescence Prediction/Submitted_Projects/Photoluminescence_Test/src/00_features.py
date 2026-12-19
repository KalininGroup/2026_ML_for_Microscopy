"""Extract per-pixel features from the time-resolved EFM cube and the static AFM channels.

Inputs (data/, git-ignored):
  instfreq.npy  (64, 128, 40000) float32  instantaneous cantilever frequency, 10 MHz sampling
  tfp.npy, shift.npy, topo.npy (64, 128)  trEFM time-to-first-peak, steady-state shift, height
  wrinkle705.ibw                          source Igor file for topo (gives the pixel size)

Output:
  results/features.npz  : X (64,128,F) feature stack, names, pixel size in metres
  results/feature_stats.json
"""
import json
import os

import numpy as np
from igor2 import binarywave as bw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

FS = 10e6          # sampling rate, Hz (documented in the support repo trefm_loading.py)
TRIG = 4000        # first sample after the light pulse (support repo: "signal starts at 4000")
BASE0, BASE1 = 500, 3500   # baseline window, before the pulse


def main():
    # --- pixel size from the Igor wave scaling -------------------------------
    w = bw.load(os.path.join(DATA, "wrinkle705.ibw"))["wave"]
    sfa = np.asarray(w["wave_header"]["sfA"], dtype=float)
    dx, dy = float(sfa[0]), float(sfa[1])          # metres per pixel, fast and slow axis
    topo_ibw = np.asarray(w["wData"][:, :, 0]).T   # (64, 128)

    topo = np.load(os.path.join(DATA, "topo.npy")).astype(np.float64)
    tfp = np.load(os.path.join(DATA, "tfp.npy")).astype(np.float64)
    shift = np.load(os.path.join(DATA, "shift.npy")).astype(np.float64)
    assert np.allclose(topo_ibw, topo), "topo.npy is not the HeightTrace channel of wrinkle705.ibw"
    ny, nx = topo.shape

    # --- features from the raw instantaneous-frequency cube ------------------
    cube = np.load(os.path.join(DATA, "instfreq.npy"), mmap_mode="r")
    assert cube.shape == (ny, nx, 40000), cube.shape
    f_base = np.zeros((ny, nx))
    f_dev = np.zeros((ny, nx))     # signed extreme deviation from baseline
    t_dev = np.zeros((ny, nx))     # time of that extreme, seconds after the trigger
    auc = np.zeros((ny, nx))       # integrated deviation over the first 1.6 ms
    tau = np.zeros((ny, nx))       # recovery time constant, seconds

    for i in range(ny):                      # one scan line at a time: 20 MB
        line = np.asarray(cube[i], dtype=np.float64)       # (128, 40000)
        b = line[:, BASE0:BASE1].mean(axis=1)
        f_base[i] = b
        seg = line[:, TRIG:TRIG + 16000] - b[:, None]      # 1.6 ms after the pulse
        k = np.argmax(np.abs(seg), axis=1)
        f_dev[i] = seg[np.arange(nx), k]
        t_dev[i] = k / FS
        auc[i] = seg.sum(axis=1) / FS
        # recovery: log-linear fit of |deviation| from the extreme to +0.8 ms
        for j in range(nx):
            tail = np.abs(seg[j, k[j]:k[j] + 8000])
            m = tail > 0.02 * max(tail[0], 1e-12)
            if m.sum() > 50:
                t = np.arange(tail.size)[m] / FS
                p = np.polyfit(t, np.log(tail[m]), 1)
                tau[i, j] = -1.0 / p[0] if p[0] < 0 else np.nan
            else:
                tau[i, j] = np.nan
        if i % 16 == 0:
            print(f"line {i}/{ny}", flush=True)
    del cube

    tau = np.where(np.isfinite(tau), tau, np.nanmedian(tau))

    names = ["topo", "shift", "tfp", "f_base", "f_dev", "t_dev", "auc", "tau"]
    X = np.dstack([topo, shift, tfp, f_base, f_dev, t_dev, auc, tau]).astype(np.float64)

    np.savez_compressed(os.path.join(RES, "features.npz"), X=X, names=np.array(names),
                        dx=dx, dy=dy)
    stats = {
        "pixel_size_x_m": dx, "pixel_size_y_m": dy,
        "field_of_view_um": [nx * dx * 1e6, ny * dy * 1e6],
        "afm_shape": [ny, nx],
        "features": {n: {"min": float(np.nanmin(X[:, :, i])), "max": float(np.nanmax(X[:, :, i])),
                         "mean": float(np.nanmean(X[:, :, i]))} for i, n in enumerate(names)},
    }
    with open(os.path.join(RES, "feature_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
