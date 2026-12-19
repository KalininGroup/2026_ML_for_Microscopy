import json, math, sys
import numpy as np
from scipy import ndimage as ndi
from skimage import io as skio

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
seed = 51
mag = int(sys.argv[1])
d = np.load(LAB + "A_s%d_m%d_2048.npy" % (seed, mag))
last = json.load(open(LAB + "A_s%d_m%d_last.json" % (seed, mag)))
meta = json.load(open(LAB + "A_s%d_meta.json" % seed))
P = np.load(LAB + "A_s%d_particles.npy" % seed)
px = last["px_nm"]
cx, cy = last["centre_nm"]
n = d.shape[0]
A = np.array([[0.1085, 0.9941], [0.9941, -0.1085]])
print("mean/std", d.mean(), d.std(), "px", px, "centre", cx, cy)


def norm(a, lo=0.5, hi=99.5):
    l, h = np.percentile(a, [lo, hi])
    return (np.clip((a - l) / (h - l + 1e-9), 0, 1) * 255).astype(np.uint8)


# particles -> pixel coordinates: truth = centre + A^T @ (img_off_nm) -> img_off = A @ (truth - centre) (A orthogonal, symmetric)
def to_pix(P, A):
    off = (A @ (P[:, :2] - np.array([cx, cy])).T).T
    return off[:, 0] / px + (n - 1) / 2, off[:, 1] / px + (n - 1) / 2


best = None
for name, AA in (("A", A), ("I", np.eye(2)), ("swap", np.array([[0, 1], [1, 0.0]])), ("rot", np.array([[0, 1], [-1, 0.0]]))):
    col, row = to_pix(P, AA)
    ok = (col > 5) & (col < n - 5) & (row > 5) & (row < n - 5) & (P[:, 2] >= 20)
    # contrast: smoothed image at particle location minus local mean
    sm = ndi.gaussian_filter(d, 1.5) - ndi.gaussian_filter(d, 12)
    vals = ndi.map_coordinates(sm, [row[ok], col[ok]], order=1)
    print(name, ok.sum(), "mean contrast at particles", vals.mean() / d.std())
# rendering with A
col, row = to_pix(P, A)
sm = ndi.gaussian_filter(d, 1.0)
img = norm(sm, 1, 99.5)
rgb = np.stack([img] * 3, -1)
skio.imsave(LAB + "A_m%d_view.png" % mag, rgb, check_contrast=False)
# crop 600x600 with circles of all particles >= 20nm
from skimage.draw import circle_perimeter
c0, r0 = 700, 700
crop = rgb[r0:r0 + 600, c0:c0 + 600].copy()
crop2 = crop.copy()
for k in range(len(P)):
    cc, rr = col[k] - c0, row[k] - r0
    if 3 < cc < 597 and 3 < rr < 597 and P[k, 2] >= 15:
        col_ = (0, 255, 0) if (P[k, 2] >= 20 and P[k, 2] <= 60 and P[k, 3] <= 1.6) else (255, 0, 0)
        rr_, cc_ = circle_perimeter(int(rr), int(cc), max(4, int(P[k, 2] / px / 2 + 3)))
        okk = (rr_ >= 0) & (rr_ < 600) & (cc_ >= 0) & (cc_ < 600)
        crop2[rr_[okk], cc_[okk]] = col_
skio.imsave(LAB + "A_m%d_crop.png" % mag, np.concatenate([crop, crop2], 1), check_contrast=False)
