"""Offline: stereo heights from a cached stereo_collect.py file against the truth (RMS after the unscored offset)."""
import sys, math, time, numpy as np
from pathlib import Path
from scipy import ndimage as ndi
from stereo import stereo_height
FIELD_MM = 1003.4
MAG = {"S2-c": 5000.0, "S2-d": 20000.0}


def rms(h, ht, m=None):
    e = h - ht
    if m is not None: e = e[m]
    e = e[np.isfinite(e)]; e = e - e.mean()
    return float(np.sqrt((e ** 2).mean()))


def load(path):
    d = dict(np.load(path))
    task = Path(path).stem.split("_")[1]
    px = FIELD_MM * 1e-3 / MAG[task] / 2048 * 1e6
    ht = -(d["wd_true"] - d["wd_offset"] - d["WD0"]) * 1e6       # um, height relative to the reported WD0
    return d, task, px, ht


if __name__ == "__main__":
    d, task, px, ht = load(sys.argv[1])
    phi = float(d["angle"]); hts = d["hts"]
    print(task, "px %.4f um, angle %.3f, h_true %.1f..%.1f std %.2f" % (px, phi, ht.min(), ht.max(), ht.std()))
    k = int(np.argmin(np.abs(hts - np.median(ht))))
    ref = d["tilt_0"][k]
    for tl in d["tilts"]:
        fr = d["tilt_%g" % tl]
        for kk in sorted({k, int(np.argmin(np.abs(hts - np.median(ht))))}):
            for blk in (5, 9):
                t0 = time.time()
                z = stereo_height(ref, fr[kk], float(tl), phi, px, -20, 80, block=blk)
                ok = np.isfinite(z)
                zf = z.copy(); zf[~ok] = np.nanmedian(z)
                print("tilt %+g frame h=%g block %d: valid %.3f rms(valid) %.2f um  rms(filled) %.2f  offset %.2f  (%.0f s)" % (
                    tl, hts[kk], blk, ok.mean(), rms(z, ht, ok), rms(zf, ht), np.nanmedian(z - ht), time.time() - t0), flush=True)
