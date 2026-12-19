# Scan path of the fork's source blur, checked against a fine reference.
# scan4d blurs the 4D data with a Gaussian sampled on the scan grid itself (5 grid px = 0.97 A in the tuner). At
# 1 A FWHM (sd 0.42 A) that kernel is nearly a delta, so it could under-blur what a continuous source does. The
# reference scans at 1 grid px (0.19 A) with the minimum source (0.05 A), blurs along the scan axes with the continuous Gaussian,
# and samples every 5th position; it is compared frame by frame and on the bright-field disc's parallax images.
#   uv run python align/twinfork/scanblur_check.py
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "align"), str(ROOT / "align/twinfork")]
import numpy as np
from scipy.ndimage import gaussian_filter1d
import twinfork as F

STEP, NS, BIN, DX = 5, 8, 8, 0.193

m = F.connect(); prof = m.profile()
m.set(mode="ronch", kV=200, corrector=True); m.aberrations(Cs_um=0)
m.set(defocus_nm=10)
for fwhm in (1.0, 2.0):
    sd = fwhm / 2.355 / DX                       # fine grid px
    R = int(np.ceil(3 * sd))
    m.set_profile(dict(prof, sourceSize=0.05))
    nf = STEP * (NS - 1) + 1 + R
    fine, _ = F.scan4d(m, ns=nf, step=1, bin=BIN)
    m.set_profile(dict(prof, sourceSize=fwhm))
    fork, _ = F.scan4d(m, ns=NS, step=STEP, bin=BIN)
    m.set_profile(dict(prof, sourceSize=0.05))
    point, _ = F.scan4d(m, ns=NS, step=STEP, bin=BIN)
    ref = gaussian_filter1d(gaussian_filter1d(fine, sd, axis=0, mode="nearest"), sd, axis=1, mode="nearest")
    ref = ref[::STEP, ::STEP][:NS, :NS]
    # compare only where the fine grid covers +-R around the coarse point on both axes
    k = [i for i in range(NS) if i * STEP >= R and i * STEP + R < nf]
    sl = np.ix_(k, k)
    a, b, c = fork[sl], ref[sl], point[sl]
    r = lambda x, y: np.corrcoef(x.ravel(), y.ravel())[0, 1]
    # per-detector-pixel images over the scan: what parallax reads
    va, vb, vc = (z.reshape(len(k), len(k), -1) for z in (a, b, c))
    sig = vb.std(axis=(0, 1)) > 0.05 * vb.std()
    ra = r(va[..., sig] - va[..., sig].mean((0, 1)), vb[..., sig] - vb[..., sig].mean((0, 1)))
    rc = r(vc[..., sig] - vc[..., sig].mean((0, 1)), vb[..., sig] - vb[..., sig].mean((0, 1)))
    print(f"source {fwhm} A FWHM (sd {sd:.2f} fine px, {sd / STEP:.2f} scan px), {len(k)}x{len(k)} interior points: "
          f"frames r(fork, ref) {r(a, b):.4f}, r(point, ref) {r(c, b):.4f}; "
          f"scan images r(fork, ref) {ra:.4f}, r(point, ref) {rc:.4f}", flush=True)
