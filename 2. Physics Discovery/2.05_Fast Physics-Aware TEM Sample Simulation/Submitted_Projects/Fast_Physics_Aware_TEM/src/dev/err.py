"""Where a prediction still differs: patch means of the error and the first FRC rings. python err.py TAG FRAME ..."""
import sys, os, pickle, numpy as np
from pathlib import Path
from mlm3 import hrtem_desc as hd
H = Path(os.environ["HK"], "data")
for f in sys.argv[2:]:
    c = pickle.loads((H / "cache" / (f + ".pkl")).read_bytes()); T = c["truth"].astype(float); p = np.load(H / sys.argv[1] / (f + ".npy")).astype(float); d = c["desc"]
    e = p - T; m = e.reshape(4, 256, 4, 256).mean((1, 3)); r = e - np.kron(m, np.ones((256, 256)))
    print("==", f, "t %.1f-%.1f" % (d["maps"]["thickness_nm"].min(), d["maps"]["thickness_nm"].max()), "std T %.4f  err %.4f  within patches %.4f  patch means x1e4:" % (T.std(), e.std(), r.std()), (m * 1e4).round(1).ravel())
    for a, b, z in hd._windows(d, {2, 4, 6, 7})[:3]:
        q = (slice(a, a + z), slice(b, b + z)); w = np.outer(np.hanning(z), np.hanning(z)); t = T[q]; x = p[q]
        k, fr = hd.frc(x, t); FT = np.abs(np.fft.fft2((t - t.mean()) * w)) ** 2; FE = np.abs(np.fft.fft2((x - t - (x - t).mean()) * w)) ** 2
        R = np.hypot(*np.meshgrid(np.fft.fftfreq(z), np.fft.fftfreq(z))); i = (R / .5 * len(k)).astype(int).ravel(); g = i < len(k)
        A = np.bincount(i[g], FT.ravel()[g], len(k)); B = np.bincount(i[g], FE.ravel()[g], len(k))
        s = np.convolve(fr, np.ones(3) / 3, "same"); bad = np.nonzero(s < .5)[0]
        print("  win", (a, b, z), "frc", fr[:7].round(2), "err/truth", np.sqrt(B / A)[:7].round(2), "bad rings", len(bad), "of", len(k), "first", bad[:8])
