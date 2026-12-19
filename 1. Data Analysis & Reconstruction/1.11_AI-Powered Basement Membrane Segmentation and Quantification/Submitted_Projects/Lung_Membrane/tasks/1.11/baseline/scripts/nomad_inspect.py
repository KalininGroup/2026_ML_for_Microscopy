"""Inspect the 9 annotated TEM pairs: shapes, mask fraction, alignment of plain TIF vs image stored in nxs."""
import sys, glob, os, h5py, numpy as np, tifffile
d = sys.argv[1]
for nx in sorted(glob.glob(os.path.join(d, "*_Basall*.nxs"))):
    n = os.path.basename(nx).split("_")[2]
    with h5py.File(nx, "r") as h:
        img = h["entry1/measurement/event1/image1/image_2d/real"][()]
        m = h["entry1/measurement/event2/image1/image_2d/real"][()]
    t = tifffile.imread(os.path.join(d, f"Os80_IIb_{n}.TIF"))
    tg = t if t.ndim == 2 else t[..., 0]
    H, W = m.shape
    c = np.corrcoef(tg[:H, :W].ravel()[::7].astype(float), img.ravel()[::7].astype(float))[0, 1]
    cf = np.corrcoef(tg[:H, :W][::-1].ravel()[::7].astype(float), img.ravel()[::7].astype(float))[0, 1]
    print(n, "tif", t.shape, t.dtype, "nxs", img.shape, "mask", m.shape, np.unique(m), "frac_pct", round(100 * (m > 0).mean(), 2),
          "corr_tif_vs_nxsimg", round(c, 3), "corr_flipud", round(cf, 3),
          "mean_in", round(float(tg[:H, :W][m > 0].mean()), 1), "mean_out", round(float(tg[:H, :W][m == 0].mean()), 1))
