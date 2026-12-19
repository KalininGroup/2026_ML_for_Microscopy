import json, sys, math
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
z = np.load(LAB + "e3_seed2.npz", allow_pickle=True)
for key in ["I0.20", "I0.30", "n1024_t0.5", "n1024_t2.0", "n512_t0.5", "n512_t2.0", "n2048_t0.5"]:
    a = z[key].astype(float)
    valid = a > 0.5 * np.median(a)
    bg = ndi.gaussian_filter(np.where(valid, a, np.median(a)), 30 * a.shape[0] / 1024)
    r = np.where(valid, a / bg - 1, 0.0)
    sig_raw = 1.4826 * np.median(np.abs(r[valid] - np.median(r[valid])))
    # noise from nn differences (insensitive to particles)
    d = (r[:, 1:] - r[:, :-1])[valid[:, 1:] & valid[:, :-1]]
    sig_nn = 1.4826 * np.median(np.abs(d)) / math.sqrt(2)
    # lag-1 correlation of raw residual
    c1 = np.mean(r[:, 1:][valid[:, 1:] & valid[:, :-1]] * r[:, :-1][valid[:, 1:] & valid[:, :-1]]) / np.var(r[valid])
    # large-scale texture: sigma after smoothing 3px
    rs = ndi.gaussian_filter(r, 3.0)
    sig_s3 = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid])))
    print(key, a.shape, "median %.0f" % np.median(a), "poisson %.5f" % (1 / math.sqrt(np.median(a))), "sig_raw %.5f sig_nn %.5f lag1 corr %.2f sig_smooth3 %.5f" % (sig_raw, sig_nn, c1, sig_s3), "(white expect %.5f)" % (sig_nn / (2 * math.sqrt(math.pi) * 3)))
