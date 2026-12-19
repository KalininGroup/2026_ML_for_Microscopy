# Figure for exp37: plain bright-field image vs the parallax-corrected one (each detector pixel's image
# moved back by its measured shift and summed, on a 2x finer grid), the measured shift field against the
# fitted aberration function, and per-quadrant coefficients.
# usage: python align/fig_parallax.py <NonFiltered .prz>
import sys; sys.path.insert(0, "align")
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import exp37_wz_parallax as X, measure as M
from scipy.ndimage import fourier_shift

B = X.binned()
m = np.asarray(B[80:120:4, 80:120:4]).sum((0, 1))
y, x = np.indices(m.shape); wd = m > 0.5 * m.max()
cen = ((x[wd].mean() + 0.5) * X.BIN - 0.5, (y[wd].mean() + 0.5) * X.BIN - 0.5); rad = np.sqrt(wd.sum() / np.pi) * X.BIN
V, th = X.virtual(B, cen, rad, slice(0, X.S), slice(0, X.S))
z = np.load("align/results/exp37_shifts.npz"); sh = z["sh_full"]
c = np.load("align/results/exp37_coeffs_mirror0.npy")[0]

plain = V.sum(0)


def up2(v):
    """2x Fourier upsampling of a real image."""
    F = np.fft.fftshift(np.fft.fft2(v)); h, w = v.shape
    G = np.zeros((2 * h, 2 * w), complex); G[h // 2:h // 2 + h, w // 2:w // 2 + w] = F
    return np.real(np.fft.ifft2(np.fft.ifftshift(G))) * 4


corr = sum(np.real(np.fft.ifft2(fourier_shift(np.fft.fft2(up2(v)), -2 * s))) for v, s in zip(V, sh))

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
crop = slice(20, 180)
ax[0].imshow(plain[crop, crop], cmap="gray"); ax[0].set_title("plain bright field (sum over the disc)")
ax[1].imshow(corr[40:360, 40:360], cmap="gray"); ax[1].set_title("parallax-corrected, 2x upsampled")
for a in ax[:2]:
    a.set_xticks([]); a.set_yticks([])
k = slice(None, None, 7)
ax[2].quiver(th[k, 0] * 1e3, th[k, 1] * 1e3, sh[k, 1], -sh[k, 0], angles="xy", color="k", width=0.003)
ax[2].set_aspect("equal"); ax[2].invert_yaxis()
ax[2].set_xlabel("detector angle x (mrad)"); ax[2].set_ylabel("detector angle y (mrad)")
ab = M.to_ab(c)
ax[2].set_title("image shift per detector pixel (every 7th)\nC1 {C1:.1f} nm, A1 {A1:.2f} nm, B2 {B2:.1f} nm, A2 {A2:.1f} nm, C3 {C3:.2f} um".format(**ab), fontsize=9)
plt.tight_layout(); plt.savefig("align/results/fig_wz_parallax.png", dpi=130)
print("saved")
