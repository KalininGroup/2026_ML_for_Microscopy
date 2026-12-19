"""1.7 P13: X-ray (SXT mosaic) to EM (ET search map) slab identification with a scale + rotation + mirror search.

Baseline (rfi_match.py 1.7) block-averages both modalities by 24 px, i.e. assumes equal pixel size, and searches
quarter turns only: same-slab top-1 = 0/3. The worm cross-section is ~1.8x larger in ET pixels than in SXT pixels
(read off the images by eye; the search below does not use that number, it scans scale 1.0-2.8).

Method (m-P13L-12): SXT at 16 px blocks; ET central crop resampled by 16*f for f in a geometric scale ladder;
both DoG band-passed (same filter as baseline); invalid pixels (SXT zeros, ET saturation) set to the median;
NCC template match over angles 0..355 step 5, with and without mirror. Score per (ET, SXT) pair = best NCC.
Control (unchanged from baseline): same-slab top-1 by best NCC over the 3 SXT mosaics.
Usage (from registration/): OMP_NUM_THREADS=4 .venv/bin/python scripts/p13_t17_scale_search.py
"""
import time, numpy as np, tifffile
from pathlib import Path
from scipy.ndimage import gaussian_filter, rotate, zoom
from skimage.feature import match_template

t0 = time.time()
root = Path("data/sxt/x")
SLABS = (10, 11, 15)
B = 16
SCALES = np.round(np.geomspace(1.0, 2.8, 12), 3)
ANGLES = np.arange(0, 360, 5)


def gray(p):
    a = tifffile.imread(p).astype(np.float32)
    return a.mean(2) if a.ndim == 3 else a


def block(a, b):
    h, w = a.shape[0] // b, a.shape[1] // b
    return a[:h * b, :w * b].reshape(h, b, w, b).mean((1, 3))


def dog(a):
    return gaussian_filter(a, 1) - gaussian_filter(a, 6)


sxt = {}
for s in SLABS:
    a = gray(next((root / "2D-cryoSXT-Data").glob(f"*slab{s}-*.tif")))
    a = block(a, B); a[a == 0] = np.median(a[a > 0])
    sxt[s] = dog(a)
et_raw = {}
for s in SLABS:
    a = gray(next((root / f"2D-cryoET-Data/Slab{s}").glob("*.tif")))
    h, w = a.shape
    a = a[int(0.12 * h):int(0.80 * h), int(0.12 * w):int(0.88 * w)]          # central crop, off the lamella edges
    bad = (a <= 0) | (a >= 65535)
    a[bad] = np.median(a[~bad])
    et_raw[s] = a
print("SXT field", sxt[10].shape, "| ET crops", {s: v.shape for s, v in et_raw.items()}, flush=True)

score = {}
for se in SLABS:
    for f in SCALES:
        b = B * f                                                 # ET px per working px
        t = dog(zoom(gaussian_filter(et_raw[se], b / 3), 1 / b, order=1))
        for mirror in (False, True):
            tm = t[:, ::-1] if mirror else t
            for ang in ANGLES:
                r = rotate(tm, ang, reshape=False, order=1)
                c = int(0.15 * min(r.shape)); r = r[c:-c, c:-c]
                for ss in SLABS:
                    if r.shape[0] >= sxt[ss].shape[0] or r.shape[1] >= sxt[ss].shape[1]:
                        continue
                    cc = match_template(sxt[ss], r)
                    k = np.unravel_index(np.argmax(cc), cc.shape)
                    v = float(cc[k])
                    if v > score.get((se, ss), (-1,))[0]:
                        score[(se, ss)] = (v, f, ang, mirror, k)
    print(f"ET slab {se} done t={time.time()-t0:.0f}s", flush=True)

correct = 0
for se in SLABS:
    for ss in SLABS:
        v, f, ang, mirror, k = score[(se, ss)]
        print(f"ET={se} SXT={ss} NCC={v:.4f} scale={f} angle={ang} mirror={mirror} top_left={k}")
    pick = max(SLABS, key=lambda ss: score[(se, ss)][0])
    correct += pick == se
    print(f"   -> ET {se} picks SXT {pick}")
print(f"same-slab top-1 by NCC {correct}/{len(SLABS)}")
fs = [score[(s, s)][1] for s in SLABS]
print("scale found on true pairs:", fs)
print(f"wall {time.time()-t0:.0f}s")
