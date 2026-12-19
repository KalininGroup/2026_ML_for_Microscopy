import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from feat2 import load, fshift
fig, ax = plt.subplots(2, 5, figsize=(20, 8.4))
def reg(k):
    c, f, px = load(k); g = f / f.mean((1, 2), keepdims=True); rel = px - px[0]; return c, g, [fshift(a, *r) for a, r in zip(g, rel)], rel
def show(a, img, t, cmap='gray'):
    lo, hi = np.percentile(img, [1, 99]); a.imshow(img, cmap=cmap, vmin=lo, vmax=hi); a.set_title(t, fontsize=10); a.axis('off')
def psd(a):
    n = a.shape[0]; w = np.hanning(n); return np.log(np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * np.outer(w, w)))) ** 2 + 1e-9)
c, g, r, rel = reg('case-021'); show(ax[0, 0], r[0], '021 STO instrument: frame 0'); show(ax[1, 0], r[2] - r[1], 'drift not in the stage log:\nregistered frame 2 - frame 1', 'RdBu')
c, g, r, rel = reg('case-073'); show(ax[0, 1], g[4], '073 graphene instrument: frame 4'); show(ax[1, 1], g[4] - fshift(r[0], *(-rel[4])), 'detector: frame 4 - moved frame 0\n(column + hot pixels stay)', 'RdBu')
c, g, r, rel = reg('case-048'); show(ax[0, 2], psd(g[2]), '048 Si instrument: spectrum frame 2'); show(ax[1, 2], psd(g[3]), 'spectrum frame 3 (focus step)')
c, g, r, rel = reg('case-025'); show(ax[0, 3], r[0], '025 graphene 200 kV beam: frame 0'); show(ax[1, 3], r[4], 'frame 4 (knock-on damage)')
c, g, r, rel = reg('case-003'); show(ax[0, 4], r[0], '003 graphene 80 kV sample: frame 0'); show(ax[1, 4], r[4] - r[0], 'registered frame 4 - frame 0:\nno step, no drift beyond the readout', 'RdBu')
plt.tight_layout(); plt.savefig('c5_examples.png', dpi=70)
